"""Single-device HiSparse resident-null ABI gate using native CUDA ops."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path


BLOCK = 128
WIDTH = 256
# Padded strides exercise gather address translation, not contiguous-only views.
GPU_STRIDE = BLOCK + 16
HOST_STRIDE = BLOCK + 4
HOT_IDS = tuple(range(129, 161))


def logical_indices(granularity):
    if granularity == BLOCK:
        return (0, 1, 2, -1)
    if granularity == 1:
        return (5, BLOCK + 7, 2 * BLOCK + 8, -1)
    raise ValueError("unsupported logical granularity")


def native_gather(ops, host, hot, source, destination, counts, logical_block_size):
    ops.hisparse_gather_compact(host, hot, source, destination, counts, logical_block_size)


def run_case(torch, ops, granularity, *, graph, null, gather=native_gather):
    device = torch.device("cuda:0")
    region = 4096 if granularity == 1 else 32

    def ints(values, dtype=torch.int32):
        return torch.tensor(values, device=device, dtype=dtype)

    def storage(blocks, stride, device, **kwargs):
        base = torch.zeros((blocks * stride, WIDTH), dtype=torch.bfloat16, device=device, **kwargs)
        return base, base.as_strided((blocks, BLOCK, WIDTH), (stride * WIDTH, WIDTH, 1))

    gpu_flat, gpu = storage(161, GPU_STRIDE, device)
    _, host = storage(4, HOST_STRIDE, "cpu", pin_memory=True)
    # Native ops require [host_blocks, block_rows * row_width]. Keep the
    # equivalent 3D view for populating and inspecting expected payloads.
    host_cache = host.view(4, BLOCK * WIDTH)

    def put(cache, block, base):
        values = (torch.arange(BLOCK, device=cache.device) % 16 + base).to(torch.bfloat16)
        cache[block].copy_(values[:, None])
        cache[block, :, WIDTH // 2:].add_(1)

    put(gpu, 0, 8)     # Null page deliberately contains a recognizable wrong value.
    put(gpu, 128, 40)  # Real resident block equals the old, incorrect sentinel.
    put(gpu, 127, 56)
    put(host, 1, 72)   # Expected data behind the null resident page.
    put(host, 2, 88)   # Distinct from actual GPU block 128 to catch false misses.
    put(host, 3, 104)
    hot_table = ints([HOT_IDS])
    residency_table = ints([[0, 128, 127]])
    host_table = ints([[1, 2, 3]])
    requests = ints([0, -1])
    state_row = ints([0])
    topk = ints([logical_indices(granularity), logical_indices(granularity)])
    hot_indices = torch.empty_like(topk)
    physical = torch.empty_like(topk)
    miss_host = torch.empty_like(topk)
    miss_hot = torch.empty_like(topk)
    miss_counts = torch.empty(2, dtype=torch.int32, device=device)
    valid_counts = torch.empty_like(miss_counts)
    hot_state = torch.empty((1, region), dtype=torch.int32, device=device)
    initial_lru = torch.arange(region, dtype=torch.int16, device=device).reshape(1, -1)
    lru = torch.empty_like(initial_lru)

    def reset():
        hot_state.fill_(-1)
        lru.copy_(initial_lru)

    def forward():
        ops.hisparse_resolve_residency(
            host_cache, gpu, hot_table, topk, hot_indices, hot_state, lru,
            state_row, region, None, None, physical, GPU_STRIDE,
            requests, host_table, BLOCK, granularity, None, valid_counts,
            miss_host, miss_hot, miss_counts, residency_table, BLOCK,
            resident_null_block=null,
        )
        gather(ops, host_cache, gpu, miss_host, miss_hot, miss_counts, granularity)

    if graph:
        torch.cuda.synchronize()
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            reset()
            forward()
        stream.synchronize()
        reset()
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            forward()
        replay = captured.replay
    else:
        replay = forward

    reset()
    replay()
    torch.cuda.synchronize()
    first_physical = physical.cpu().tolist()
    first_swap = miss_counts.cpu().tolist()
    if first_swap != [1, 0] or valid_counts.cpu().tolist() != [3, 0]:
        raise AssertionError("unexpected first gather or valid-count geometry")
    if first_physical[0][3] != -1 or first_physical[1] != [-1] * 4:
        raise AssertionError("invalid selection and Graph padding must remain masked")

    def payload(encoded):
        # The consumer receives addresses in the padded attention row space.
        return gpu_flat[encoded:encoded + granularity].cpu()

    a, b, c = logical_indices(granularity)[:3]
    offsets = [value % BLOCK if granularity == 1 else 0 for value in (a, b, c)]
    first, second, third = first_physical[0][:3]
    if null == 0:
        if not (first // GPU_STRIDE in HOT_IDS and second == 128 * GPU_STRIDE + offsets[1]):
            raise AssertionError("null 0 did not resolve to hot or real block 128 was lost")
        torch.testing.assert_close(payload(first), host[1, offsets[0]:offsets[0] + granularity])
        torch.testing.assert_close(payload(second), gpu[128, offsets[1]:offsets[1] + granularity].cpu())
    else:
        if first != offsets[0] or second // GPU_STRIDE not in HOT_IDS:
            raise AssertionError("old sentinel did not reproduce the wrong address routing")
        torch.testing.assert_close(payload(first), gpu[0, offsets[0]:offsets[0] + granularity].cpu())
        torch.testing.assert_close(payload(second), host[2, offsets[1]:offsets[1] + granularity])
    if third != 127 * GPU_STRIDE + offsets[2]:
        raise AssertionError("ordinary resident address changed")
    torch.testing.assert_close(payload(third), gpu[127, offsets[2]:offsets[2] + granularity].cpu())

    first_payload = [payload(index).clone() for index in (first, second, third)]
    # After a completed first replay, mutate only the relevant host backing.
    # A genuine hot hit preserves the data already in the GPU cache.
    host[1 if null == 0 else 2].fill_(0)
    replay()
    torch.cuda.synchronize()
    if miss_counts.cpu().tolist() != [0, 0] or physical.cpu().tolist() != first_physical:
        raise AssertionError("repeat selection did not take the stable hot-hit path")
    for index, expected in zip((first, second, third), first_payload):
        torch.testing.assert_close(payload(index), expected, rtol=0, atol=0)
    return dict(logical_block_size=granularity, row_bytes=WIDTH * gpu.element_size(),
                graph=graph, resident_null_block=null,
                first_gather_blocks=first_swap[0], repeat_gather_blocks=0,
                classification="correct" if null == 0 else "reproduced_wrong_routing")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", metavar="MODULE:FUNCTION",
                        help="replace only gather, using the microbenchmark launcher signature")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    gather = native_gather
    if args.candidate:
        module, sep, name = args.candidate.partition(":")
        if not sep or not module or not name:
            parser.error("candidate must be MODULE:FUNCTION")
        gather = getattr(importlib.import_module(module), name)
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("Expose exactly one SM80 device for this gate")
    torch.cuda.set_device(0)
    importlib.import_module("vllm._C_stable_libtorch")
    ops = torch.ops._C_cache_ops
    schema = torch._C._dispatch_find_schema_or_throw("_C_cache_ops::hisparse_resolve_residency", "").schema()
    if not str(schema).endswith("int resident_null_block=0) -> ()"):
        raise RuntimeError("Installed HiSparse resolver does not expose the expected null-block ABI")
    for name in ("hisparse_resolve_residency", "hisparse_gather_compact"):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(f"_C_cache_ops::{name}", "CUDA"):
            raise RuntimeError(f"Installed extension lacks the CUDA implementation for {name}")
    with torch.inference_mode():
        cases = [run_case(torch, ops, logical, graph=graph, null=null, gather=gather)
                 for logical in (BLOCK, 1) for graph in (False, True) for null in (0, BLOCK)]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(status="passed", schema=str(schema), cases=cases, gather=args.candidate or "native",
                       scope="synthetic physical-address and KV payload correctness, no model"),handle,indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
