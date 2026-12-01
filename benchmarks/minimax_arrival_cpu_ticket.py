"""A leased CPU-only main-KV copy; publication stays on the scheduler thread."""

import os
from time import perf_counter_ns
import torch

from benchmarks.minimax_arrival_cpu_runs import plan_cpu_main_copy, try_copy_cpu_main


def fingerprint(tensor):
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)


class CpuMainTicket:
    def __init__(self, cache, live, source, destinations, rows):
        if (rows.device.type != "cpu" or rows.ndim != 1 or not rows.numel()
                or rows.dtype not in (torch.int32, torch.int64)):
            raise ValueError("pending CPU main copy needs CPU integer rows")
        self.cache, self.live, self.source = cache, live, source
        self.rows = rows.detach().to(dtype=torch.long, copy=True)
        self.destinations = tuple(tuple(pair) for pair in destinations)
        self.sources = tuple(tuple(cache.get(source, layer)[:2]) for layer in range(cache.layers))
        self.bindings = tuple(tuple(fingerprint(dst) for dst in pair) for pair in self.destinations)
        count = self.rows.numel()
        if len(self.destinations) != cache.layers or any(len(pair) != 2 for pair in self.destinations):
            raise ValueError("pending CPU main copy lacks all K/V layers")
        for srcs, dsts in zip(self.sources, self.destinations, strict=True):
            for src, dst in zip(srcs, dsts, strict=True):
                if (src.device.type != "cpu" or dst.device.type != "cpu"
                        or src.dtype != torch.bfloat16 or dst.dtype != torch.bfloat16
                        or src.shape != (count, 1, cache.head_dim)
                        or dst.shape[1:] != (1, cache.head_dim)
                        or not src.is_contiguous() or not dst.is_contiguous()):
                    raise ValueError("pending copy may touch CPU BF16 main KV only")
        source_ranges = [(src.data_ptr(), src.data_ptr() + src.numel() * src.element_size())
                         for pair in self.sources for src in pair]
        target_ranges = sorted((dst.data_ptr(), dst.data_ptr() + dst.numel() * dst.element_size())
                               for pair in self.destinations for dst in pair)
        if (any(end > next_start for (_, end), (next_start, _) in zip(target_ranges, target_ranges[1:]))
                or any(a < d and c < b for a, b in source_ranges for c, d in target_ranges)):
            raise ValueError("pending CPU main copy buffers alias each other or the source bank")
        limit = min(dst.shape[0] for pair in self.destinations for dst in pair)
        lo, hi = torch.aminmax(self.rows)
        if int(lo) < 0 or int(hi) >= limit or self.rows.unique().numel() != count:
            raise ValueError("pending CPU main copy has out-of-range or duplicate rows")
        self.plan = (plan_cpu_main_copy(self.rows, target_rows=limit, max_runs=cache.cpu_main_copy_max_runs)
                     if cache.cpu_main_copy_max_runs and cache.head_dim == 128 else None)
        self.start = None
        if self.plan is None and not cache.cpu_main_copy_max_runs and cache.cpu_contiguous_copy:
            if count == 1 or bool((self.rows[1:] - self.rows[:-1] == 1).all()):
                self.start = int(self.rows[0])
        self.started = self.complete = self.consumed = False
        self.stats = dict(fast_tensor_copies=0, run_tensor_copies=0, scatter_tensor_copies=0)
        self.execution = None

    @torch.inference_mode()
    def copy(self):
        """Only CPU tensor work. The owner must join before releasing native rows."""
        if self.started:
            raise RuntimeError("CPU main ticket was executed more than once")
        self.started = True
        self.execution = dict(intraop_threads=torch.get_num_threads(),
                              affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
        start = perf_counter_ns()
        for srcs, dsts in zip(self.sources, self.destinations, strict=True):
            for src, dst in zip(srcs, dsts, strict=True):
                if self.plan is not None and try_copy_cpu_main(self.plan, dst, src):
                    kind = "run_tensor_copies"
                elif self.start is not None and dst.is_contiguous() and src.is_contiguous():
                    dst.narrow(0, self.start, self.rows.numel()).copy_(src)
                    kind = "fast_tensor_copies"
                else:
                    dst.index_copy_(0, self.rows, src)
                    kind = "scatter_tensor_copies"
                self.stats[kind] += 1
        self.execution["copy_ns"] = perf_counter_ns() - start
        self.complete = True
        return self

    def consume(self, cache, live, source, destinations, rows):
        """Recheck the current native allocation before the caller writes index KV."""
        bindings = tuple(tuple(fingerprint(dst) for dst in pair[:2]) for pair in destinations)
        if (cache is not self.cache or live != self.live or source != self.source
                or not self.complete or self.consumed or rows.device.type != "cpu"
                or bindings != self.bindings or not torch.equal(rows, self.rows)):
            raise ValueError("pending CPU main copy is incomplete, reused or belongs to another allocation")
        self.consumed = True
        return dict(self.stats)
