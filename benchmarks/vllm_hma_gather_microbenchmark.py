"""Measure native HiSparse compact gathers on one A100 with synthetic KV pages."""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
from statistics import median


PAGE_ROWS = 128
WIDTH = 256  # BF16: 512 bytes per row.
ROW_BYTES = WIDTH * 2
PAGE_BYTES = PAGE_ROWS * ROW_BYTES
TOP_K = 16
GPU_BLOCK_ROWS_STRIDE = PAGE_ROWS + 16


def geometry(batch, misses, working_set_mib):
    if batch < 1 or not 0 <= misses <= TOP_K or working_set_mib < 1:
        raise ValueError("invalid gather geometry")
    payload = batch * misses * PAGE_BYTES
    banks = max(1, math.ceil(working_set_mib * 2**20 / payload)) if payload else 1
    grid = (batch, min(8, max(1, 64 // batch)), 1)
    return banks, payload, grid


def native_launcher(ops, host, hot, source, destination, counts, logical_block_size):
    ops.hisparse_gather_compact(host, hot, source, destination, counts, logical_block_size)


def _case(torch, ops, launchers, batch, misses, working_set_mib, warmup, repeats):
    banks, payload, grid = geometry(batch, misses, working_set_mib)
    device = torch.device("cuda:0")
    pages = max(1, batch * misses)
    host_pages = banks * pages
    host = torch.empty((host_pages, PAGE_ROWS * WIDTH), dtype=torch.bfloat16, pin_memory=True)
    if not host.is_pinned():
        raise RuntimeError("Compact gather requires pinned CPU storage")
    host_bits = host.view(torch.int16).view(host_pages, PAGE_ROWS, WIDTH)
    # Distinct pages, row sentinels, and a distinct vector per row make
    # cross-request reuse and row-stride mistakes visible in verification.
    page_bits = torch.arange(host_pages, dtype=torch.int32).to(torch.int16)
    host_bits.copy_(page_bits[:, None, None].expand_as(host_bits))
    host_bits[:, :, 0] = torch.arange(PAGE_ROWS, dtype=torch.int16)
    host_bits[:, :, -1] = 12345

    backing = torch.empty((pages, GPU_BLOCK_ROWS_STRIDE, WIDTH), dtype=torch.bfloat16, device=device)
    hot = backing[:, :PAGE_ROWS]
    source = torch.full((banks, batch, TOP_K), -1, dtype=torch.int32, device=device)
    destination = torch.full((batch, TOP_K), -1, dtype=torch.int32, device=device)
    counts = torch.full((batch,), misses, dtype=torch.int32, device=device)
    if misses:
        addresses = torch.arange(pages, dtype=torch.int32, device=device).reshape(misses, batch).T
        destination[:, :misses] = addresses * PAGE_ROWS
        offsets = torch.arange(banks, dtype=torch.int32, device=device) * pages
        source[:, :, :misses] = (offsets[:, None, None] + addresses) * PAGE_ROWS

    padding_guard = 23456
    results = []
    for label, launcher in launchers:
        def invoke(bank):
            launcher(ops, host, hot, source[bank], destination, counts, PAGE_ROWS)

        def verify(bank):
            bits = backing.view(torch.int16).cpu()
            if misses:
                expected = host_bits[bank * pages:(bank + 1) * pages]
                torch.testing.assert_close(bits[:, :PAGE_ROWS], expected, rtol=0, atol=0)
            elif not bool(bits.eq(padding_guard).all()):
                raise AssertionError("Zero-miss gather modified the cache")
            if not bool(bits[:, PAGE_ROWS:].eq(padding_guard).all()):
                raise AssertionError("Gather modified GPU block padding")

        backing.view(torch.int16).fill_(padding_guard)
        invoke(0)
        verify(0)
        stable_sources = source.unbind(0)
        torch.cuda.synchronize()
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            for bank_source in stable_sources:
                launcher(ops, host, hot, bank_source, destination, counts, PAGE_ROWS)
        for _ in range(warmup):
            capture.replay()
        torch.cuda.synchronize()

        times = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            capture.replay()
            stop.record()
            stop.synchronize()
            times.append(start.elapsed_time(stop) / banks)
        verify(banks - 1)
        milliseconds = median(times)
        if milliseconds <= 0:
            raise RuntimeError("Invalid CUDA event duration")
        results.append(dict(launcher=label, batch=batch, misses_per_request=misses,
                            selected_block_slots_per_request=TOP_K,
                            logical_block_size=PAGE_ROWS, row_bytes=ROW_BYTES,
                            working_set_host_bytes=banks * payload, host_storage_bytes=host.numel() * host.element_size(),
                            payload_bytes_per_kernel=payload, effective_gb_s=payload / (milliseconds * 1e6),
                            median_ms_per_kernel=milliseconds, sample_ms_per_kernel=times,
                            plans_per_graph_replay=banks, warm_replays=warmup, timed_replays=repeats,
                            expected_grid=grid if label == "native" else None,
                            native_threads_per_cta=512 if label == "native" else None,
                            verified_eager_and_graph_bytes=True, host_pinned=host.is_pinned(),
                            host_stride_bytes=host.stride(0) * host.element_size(),
                            gpu_stride_bytes=hot.stride(0) * hot.element_size()))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--working-set-mib", type=int, default=96)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--candidate", metavar="MODULE:FUNCTION",
                        help="optional launcher with the same signature as native_launcher")
    args = parser.parse_args(argv)
    if args.output.exists() or min(args.working_set_mib, args.warmup, args.repeats) < 1:
        parser.error("select a fresh output and positive workload controls")
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("Expose exactly one SM80 device for this gate")
    torch.cuda.set_device(0)
    importlib.import_module("vllm._C_stable_libtorch")
    if not torch._C._dispatch_has_kernel_for_dispatch_key("_C_cache_ops::hisparse_gather_compact", "CUDA"):
        raise RuntimeError("Installed native compact gather CUDA kernel missing")
    ops = torch.ops._C_cache_ops
    launchers = [("native", native_launcher)]
    if args.candidate:
        module, sep, name = args.candidate.partition(":")
        if not sep or not module or not name:
            parser.error("candidate must be MODULE:FUNCTION")
        launchers.append(("candidate", getattr(importlib.import_module(module), name)))
    properties = torch.cuda.get_device_properties(0)
    with torch.inference_mode():
        cases = [row for batch in (24, 31) for misses in (0, 1, 4, 8, 16)
                 for row in _case(torch, ops, launchers, batch, misses,
                                  args.working_set_mib, args.warmup, args.repeats)]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(dict(scope="synthetic pinned Torch CPU memory, not production registered shared mmap or NUMA",
                       timing="CUDA event span over a graph of disjoint host-page plans divided by its kernel count",
                       gpu=properties.name, sm_count=properties.multi_processor_count,
                       device_memory_bytes=properties.total_memory, l2_cache_bytes=getattr(properties,"L2_cache_size",None),
                       torch_version=torch.__version__, cuda_build=torch.version.cuda, cases=cases),handle,indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
