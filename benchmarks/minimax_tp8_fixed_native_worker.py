"""Diagnostic-only scheduler barrier for ordinary, resident MiniMax TP8 generation."""

import hashlib
import json
import os
from pathlib import Path
import time


class Gate:
    def __init__(self, ids):
        self.ids = tuple(ids)
        if len(self.ids) != 8 or len(set(self.ids)) != 8:
            raise ValueError("requires eight distinct native requests")
        self.released = False
        self.ready = None
        self.start = None

    def allow(self, batch):
        if self.released:
            return True
        if self.start is None:
            self.start = time.monotonic()
        if time.monotonic() - self.start > 300:
            raise TimeoutError("ordinary prefill could not reach the fixed decode wave")
        rids = tuple(q.rid for q in batch.reqs)
        if len(set(rids)) != len(rids) or not set(rids).issubset(self.ids):
            raise ValueError("foreign or duplicate request at resident barrier")
        if any(len(q.output_ids) > 1 for q in batch.reqs):
            raise ValueError("decode already advanced before native barrier")
        if len(rids) != 8 or any(not q.output_ids for q in batch.reqs):
            return False
        if rids != self.ids:
            raise ValueError("native order differs from the import wave: " + repr(rids))
        self.ready = [
            (q.rid, len(q.origin_input_ids), int(q.output_ids[0])) for q in batch.reqs
        ]
        self.released = True
        return True


def install():
    import torch.distributed as dist
    from sglang.srt.managers import scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    raw = Path(scheduler.__file__).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "fc96ed4b680fdf55621a5397f844cfd4cbd30213f44eec8a888b7cce75cafe60"
    ):
        raise ValueError("wrong native scheduler revision")
    root = Path(os.environ["MM_TP8_NATIVE_CAPTURE"])
    gate = Gate(json.loads((root / "targets.json").read_bytes()))
    update = scheduler.Scheduler.update_running_batch
    native = ModelRunner.forward
    replay = FullCudaGraphBackend.replay
    state = dict(current=None, graph=False, steps=0)

    def guarded(self, batch):
        if self.is_mixed_chunk or self.enable_hisparse or not self.enable_overlap:
            raise ValueError("requires ordinary resident, overlap on, unmixed prefill")
        # The native planner has already prioritized prefill and merged completed
        # reqs. Returning None before update leaves the live KV, slots, sampled
        # token and allocation bookkeeping with the stock running batch.
        if not gate.allow(batch):
            return None
        return update(self, batch)

    def graph(self, shape_key, static_forward_batch, **kwargs):
        result = replay(self, shape_key, static_forward_batch, **kwargs)
        if state["current"] is not None:
            if (
                state["graph"]
                or static_forward_batch is not state["current"]
                or int(shape_key.size) != 8
            ):
                raise ValueError("wrong full graph or padded B")
            state["graph"] = True
        return result

    def forward(self, forward_batch, *args, **kwargs):
        b = forward_batch
        if not b.forward_mode.is_decode() or not set(gate.ids).intersection(
            b.rids or ()
        ):
            return native(self, b, *args, **kwargs)
        if not gate.released or tuple(b.rids) != gate.ids or b.batch_size != 8:
            raise ValueError("native decode left fixed B8 or ran before barrier")
        if state["steps"] == 0:
            actual = list(
                zip(b.input_ids.reshape(-1).tolist(), b.seq_lens.reshape(-1).tolist())
            )
            if actual != [(first, n + 1) for _, n, first in gate.ready]:
                raise ValueError(
                    "first real D inputs differ from untouched native P boundary"
                )
        state.update(current=b, graph=False)
        result = native(self, b, *args, **kwargs)
        if not state["graph"] or not result.can_run_graph:
            raise ValueError("native B8 decode missed actual full CUDA graph replay")
        state.update(current=None, steps=state["steps"] + 1)
        if state["steps"] == 512:
            rank = dist.get_rank()
            if dist.get_world_size() != 8:
                raise ValueError("expected eight independent TP workers")
            with (root / f"native-b8-{rank}.json").open("x") as f:
                json.dump(dict(rank=rank, steps=512, batch=8, ready=gate.ready), f)
        return result

    scheduler.Scheduler.update_running_batch = guarded
    FullCudaGraphBackend.replay = graph
    ModelRunner.forward = forward


if __name__ in ("__main__", "__mp_main__"):
    from benchmarks.minimax_resident import install_projection

    install_projection()
    install()
if __name__ == "__main__":
    import multiprocessing
    import sys
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args

    multiprocessing.set_start_method("spawn")
    launch_server(prepare_server_args(sys.argv[1:]))
