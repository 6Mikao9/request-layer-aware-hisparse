"""Pinned MiniMax sparse decode overlay and a single-device VMM graph check."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile


SOURCE = "kernels/ops/attention/minimax_sparse/decode/topk_sparse.py"
MODULE = "sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse"
PIN = "a82e36df76bd6cf6128fa8e6f4ead4cd0bb7b6f177cbcd56eabc52e1c257d577"
OLD = b"slots = (slots + max_slots) % max_slots  # safety against negative"
NEW = b"slots = tl.maximum(slots, 0) % max_slots  # dummy slots read mapped row zero"
ANCHOR = b"hisparse_topk_counter = hisparse_topk_counter + 1"


def patch_source(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized pinned MiniMax sparse decode source")
    start = raw.index(ANCHOR) + len(ANCHOR)
    end = raw.index(b"elif PAGED_CONTIG:", start)
    segment = raw[start:end]
    if segment.count(OLD) != 1:
        raise ValueError("changed MiniMax HiSparse slot translation")
    return raw[:start] + segment.replace(OLD, NEW) + raw[end:]


def apply_overlay(overlay):
    """Detach the path to the kernel from the stock symlink mirror and patch it."""
    overlay = Path(overlay)
    if overlay.is_symlink() or not overlay.is_dir():
        raise ValueError("expected a private MiniMax overlay directory")
    relative = Path("sglang") / SOURCE
    target = overlay / relative
    raw = target.read_bytes()
    patched = patch_source(raw)

    parent = overlay
    for name in relative.parts[:-1]:
        directory = parent / name
        if directory.is_symlink():
            source = directory.resolve(strict=True)
            with tempfile.TemporaryDirectory(dir=parent) as staging:
                replacement = Path(staging) / name
                replacement.mkdir()
                for item in source.iterdir():
                    (replacement / item.name).symlink_to(item, target_is_directory=item.is_dir())
                directory.unlink()
                replacement.rename(directory)
        parent = directory

    with tempfile.TemporaryDirectory(dir=parent) as staging:
        replacement = Path(staging) / target.name
        replacement.write_bytes(patched)
        target.unlink()
        replacement.rename(target)
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(),
                patched_sha256=hashlib.sha256(patched).hexdigest())


def gpu_check(stock_source):
    import importlib
    import torch

    from runtime.elastic_memory import CudaVmmBackend

    patched = patch_source(stock_source.read_bytes())
    module = importlib.import_module(MODULE)
    if Path(module.__file__).read_bytes() != patched:
        raise ValueError("GPU check requires the exact patched kernel in the active overlay")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("GPU check requires exactly one visible SM80 device")

    torch.cuda.set_device(0)
    backend = CudaVmmBackend(torch)
    chunk = backend.granularity
    head_dim, q_heads, block_size = 128, 8, 64
    row_bytes = head_dim * 2
    if chunk % row_bytes or chunk // row_bytes <= block_size:
        raise ValueError("VMM granularity does not fit this token-row fixture")

    def cache():
        # Keep the second half of the tensor's advertised rows unmapped.
        va = backend.reserve(2 * chunk, chunk)
        handle, = backend.create(1, chunk)
        backend.map(va, 0, chunk, [handle])
        return backend.tensor(va, 2 * chunk).view(torch.bfloat16).view(-1, 1, head_dim)

    k, v = cache(), cache()
    v[0].fill_(1)
    v[1].fill_(2)
    v[2].fill_(3)
    q = torch.ones((2, q_heads, head_dim), dtype=torch.bfloat16, device="cuda")
    req_to_token = torch.zeros((2, block_size), dtype=torch.int32, device="cuda")
    seq_lens = torch.ones(2, dtype=torch.int32, device="cuda")
    req_slots = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    topk = torch.zeros((1, 2, 1), dtype=torch.int32, device="cuda")
    slots = torch.zeros((1, 2, block_size), dtype=torch.int32, device="cuda")
    req_to_token[1, 0] = 1
    slots[0, 1, 0] = 1

    def decode(resolved=None):
        return module.flash_decode_with_gqa_share_sparse(
            q, None, k, v, req_to_token, seq_lens, req_slots, block_size, topk,
            hisparse_slots=resolved,
        )

    # Native logical row lookup is the reference for the same legal locations.
    reference_first = decode()
    req_to_token[1, 0] = 2
    reference_second = decode()
    torch.testing.assert_close(reference_first[:, 0, 0], q.new_tensor([1, 2]))
    torch.testing.assert_close(reference_second[:, 0, 0], q.new_tensor([1, 3]))

    slots[0, 0].fill_(-1)
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        decode(slots)
    torch.cuda.current_stream().wait_stream(warmup)
    backend.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = decode(slots)
    graph.replay()
    torch.testing.assert_close(output, reference_first, rtol=0, atol=0)
    slots[0, 1, 0] = 2
    graph.replay()
    torch.testing.assert_close(output, reference_second, rtol=0, atol=0)
    smooth = gpu_check_smooth_base(module, torch, backend)
    return dict(device=torch.cuda.get_device_name(0), graph_replays=2, padding_slot=-1,
                mapped_rows=chunk // row_bytes, advertised_rows=k.shape[0],
                smooth_combined_view=smooth,
                patched_sha256=hashlib.sha256(patched).hexdigest())


def gpu_check_smooth_base(module, torch, backend):
    """The same captured attention reads resident/hot regions with a stable combined pointer.

    A mapped padding/base chunk and a resident chunk are separated by an unmapped
    hole. This exercises Triton's pointer validation and Graph replay without a
    model; it does not measure performance or prove full-model correctness.
    """
    from runtime import elastic_memory as em
    chunk, dim, page, heads = backend.granularity, 128, 64, 8
    row_bytes = dim * 2
    per_chunk = chunk // row_bytes
    specs = [em.BufferSpec(p, row_bytes, em.SWITCHABLE, layer=0, pad_rows=page,
                           shape=(1, dim), dtype="bfloat16") for p in ("k", "v")]
    layout = em.Layout(specs, chunk_bytes=chunk, max_tokens=per_chunk,
                       hot_rows=2 * per_chunk - page, page_tokens=page)
    memory = em.ElasticMemory(layout, backend, physical_chunks=8, torch=torch)
    memory.configure_base_anchors({0})
    memory.resize(tokens=page, hot_rows=page, offloaded=())
    offset = memory.buffers["k"].hot_offset
    assert offset == 2 * per_chunk
    assert memory.buffers["k"].chunks[0] is not None
    assert memory.buffers["k"].chunks[1] is None
    k, v = memory.view("k"), memory.view("v")
    v[offset + 1].fill_(2)
    v[offset + 2].fill_(3)
    q = torch.ones((2, heads, dim), device="cuda", dtype=torch.bfloat16)
    table = torch.zeros((2, page), device="cuda", dtype=torch.int32)
    seq = torch.ones(2, device="cuda", dtype=torch.int32)
    req = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    topk = torch.zeros((1, 2, 1), device="cuda", dtype=torch.int32)
    slots = torch.full((1, 2, page), -1, device="cuda", dtype=torch.int32)
    slots[0, 1, 0] = offset + 1

    def call(key, value, locations=None):
        return module.flash_decode_with_gqa_share_sparse(
            q, None, key, value, table, seq, req, page, topk, hisparse_slots=locations)

    table[1, 0] = 1
    reference = call(memory.view("k", "resident"), memory.view("v", "resident"))
    table[1, 0] = 2
    reference_second = call(memory.view("k", "resident"), memory.view("v", "resident"))
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        call(k, v, slots)
    torch.cuda.current_stream().wait_stream(warm)
    backend.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call(k, v, slots)
    graph.replay()
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    slots[0, 1, 0] = offset + 2
    graph.replay()
    torch.testing.assert_close(output, reference_second, rtol=0, atol=0)
    backend.synchronize()
    memory.resize(tokens=page, hot_rows=page, offloaded={0})
    v[1].fill_(3)
    slots[0, 1, 0] = 1
    graph.replay()
    torch.testing.assert_close(output, reference_second, rtol=0, atol=0)
    backend.synchronize()
    memory.resize(tokens=page, hot_rows=page, offloaded=())
    slots[0, 1, 0] = offset + 2
    graph.replay()
    torch.testing.assert_close(output, reference_second, rtol=0, atol=0)
    backend.synchronize()
    memory.check()
    return dict(graph_replays=4, base_anchor_layers=[0], hot_offset_rows=offset,
                physical_chunks=len(memory.handles), mapped_chunks=memory.used_chunks,
                unmapped_middle_chunk=memory.buffers["k"].chunks[1] is None,
                transitions=["resident", "resident", "offloaded", "resident"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("patch-source", "gpu-check"))
    parser.add_argument("stock_source", type=Path)
    args = parser.parse_args()
    if args.action == "patch-source":
        sys.stdout.buffer.write(patch_source(args.stock_source.read_bytes()))
    else:
        print(json.dumps(gpu_check(args.stock_source), sort_keys=True))


if __name__ == "__main__":
    main()
