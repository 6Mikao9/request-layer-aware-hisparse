"""Isolated C4 miss-plan measurement for the pinned V4 PD decoder."""

import json
import os
from pathlib import Path

import torch


def valid_counts(top_k, seq_lens, real):
    lanes = torch.arange(top_k.shape[0], device=top_k.device) < real
    valid = (top_k >= 0) & (top_k < seq_lens.reshape(-1, 1)) & lanes[:, None]
    return valid.sum(), lanes


def install(directory):
    from sglang.srt.managers import hisparse_coordinator as hc
    from sglang.srt.managers.scheduler import Scheduler, get_parallel

    _install(directory, hc, Scheduler, get_parallel)


def _install(directory, hc, Scheduler, get_parallel):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    cls = hc.HiSparseCoordinator
    native_init = cls.__init__
    native_swap = hc.load_cache_to_device_buffer_dsv4_mla
    native_run = Scheduler.run_batch
    active = {}

    def init(self, *args, **kwargs):
        native_init(self, *args, **kwargs)
        if not self.is_dsv4_hisparse or self.enable_prefetch or self.skip_io:
            raise ValueError(
                "V4 diagnostic requires native C4 swap I/O without shared-index prefetch"
            )
        layers, slots, _ = self.req_device_buffer_tokens.shape
        dev = self.req_device_buffer_tokens.device
        totals = torch.zeros((layers, 2), dtype=torch.int64, device=dev)
        src = torch.empty(
            (slots, self.spec_swap.miss_plan_capacity), dtype=torch.int64, device=dev
        )
        dst = torch.empty_like(src, dtype=torch.int32)
        count = torch.zeros(slots, dtype=torch.int32, device=dev)
        active.update(totals=totals, src=src, dst=dst, count=count)

        def selected(req_pool_indices, compressed_seq_lens, top_k_result, layer_id):
            if top_k_result.ndim != 2:
                raise ValueError("C4 diagnostic requires ordinary decode")
            selected_count, _ = valid_counts(
                top_k_result, compressed_seq_lens, self.num_real_reqs
            )
            totals[layer_id, 0].add_(selected_count)
            active["layer"] = layer_id
            try:
                return type(self).swap_in_selected_pages(
                    self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id
                )
            finally:
                active.pop("layer", None)

        self.swap_in_selected_pages = selected

    def swap(**kwargs):
        if "layer" not in active or kwargs.get("miss_src") is not None:
            raise RuntimeError("unexpected C4 miss-plan ownership")
        n = kwargs["top_k_tokens"].shape[0]
        counts = active["count"][:n]
        counts.zero_()
        result = native_swap(
            **kwargs,
            miss_src=active["src"][:n],
            miss_dst=active["dst"][:n],
            miss_count=counts,
        )
        lanes = torch.arange(n, device=counts.device) < kwargs["num_real_reqs"]
        active["totals"][active["layer"], 1].add_((counts * lanes).sum())
        return result

    def run(self, batch, *args, **kwargs):
        if not batch.forward_mode.is_decode() or "totals" not in active:
            return native_run(self, batch, *args, **kwargs)
        torch.cuda.synchronize()
        active["totals"].zero_()
        torch.cuda.synchronize()
        result = native_run(self, batch, *args, **kwargs)
        torch.cuda.synchronize()
        rows = active["totals"].cpu().tolist()
        if any(m < 0 or m > s for s, m in rows):
            raise RuntimeError("C4 miss count exceeds original selections")
        record = dict(
            step=self.forward_ct,
            batch=len(batch.reqs),
            rank=int(get_parallel().tp_rank),
            graph_eligible=getattr(result, "can_run_cuda_graph", None),
            c4_pool_selected_misses=rows,
        )
        with (path / f"rank-{get_parallel().tp_rank}-pid-{os.getpid()}.jsonl").open(
            "a"
        ) as f:
            print(json.dumps(record), file=f)
        return result

    cls.__init__ = init
    hc.load_cache_to_device_buffer_dsv4_mla = swap
    Scheduler.run_batch = run
