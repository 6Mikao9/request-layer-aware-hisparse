"""Release a complete GLM file-P/D wave into pinned native overlap and verify returned full graphs."""

import hashlib
import inspect
import json
import os
from pathlib import Path

from benchmarks.minimax_steady_window import OUTPUT, WARM, Window

PINS = {
    "srt/model_executor/model_runner.py": "c3e8e4cab00b8d6a4303c8332ff5e2fea4618c57000aa2c9b4b78b42eeaab6a7",
    "srt/model_executor/runner_backend/full_cuda_graph_backend.py": "4cdf861b6dbf61d2875598602c77855df06910784fcec43c89fc132cc99bf217",
    "srt/model_executor/runner/decode_cuda_graph_runner.py": "82652e80a5b1e9d4fa6e49e8ec6daf707afc18a7fe0a8d7b7008358f824ae0f2",
    "srt/model_executor/forward_batch_info.py": "b0b088d7f94da12037330c9728a5746466f09508c0f8e49d40d4b4803a4a0b2d",
}


def verify(package):
    for name, expected in PINS.items():
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != expected:
            raise ValueError("unsupported GLM graph source " + name)


class Barrier:
    def __init__(self, order):
        self.order = tuple(order)
        if not order or len(set(order)) != len(order):
            raise ValueError("empty or duplicate wave")
        self.released = False

    def ordered(self, ready):
        # Snapshot the authoritative waiting queue; keep its requests visible to allocation and PR pressure accounting.
        by_id = {q.rid: q for q in ready}
        if (
            len(by_id) != len(ready)
            or by_id.keys() - set(self.order)
            or any(len(q.output_ids) != 1 for q in ready)
        ):
            raise ValueError("foreign, duplicate or uncommitted GLM request")
        if len(ready) != len(self.order):
            return []
        wave = [by_id[rid] for rid in self.order]
        if len({q.kv.req_pool_idx for q in wave}) != len(wave):
            raise ValueError("overlapping native request slots")
        return wave


def install(module, package):
    verify(package)
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )
    from sglang.srt.runtime_context import get_parallel
    import torch
    import torch.distributed as dist

    raw = Path(os.environ["GLM51_PD_WAVE"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != os.environ["GLM51_PD_WAVE_SHA"]:
        raise ValueError("changed GLM selector")
    spec = json.loads(raw)
    gate = Barrier([r["rid"] for r in spec["requests"]])
    cls = module.SchedulerDisaggregationDecodeMixin
    original = cls._get_new_prebuilt_batch

    def get_batch(s, running_batch):
        if (
            gate.released
            or not s.waiting_queue
            or all(module.is_health_check_req(q) for q in s.waiting_queue)
        ):
            return original(s, running_batch)
        wave = gate.ordered(s.waiting_queue)
        if not wave:
            return None
        s.waiting_queue[:] = wave
        p = get_parallel()
        if (
            p.tp_size != 8
            or not s.enable_overlap
            or s.schedule_stream.cuda_stream == s.forward_stream.cuda_stream
        ):
            raise ValueError("requires TP8 native overlap streams")
        frame = inspect.currentframe().f_back
        loop = inspect.unwrap(s.event_loop_overlap_disagg_decode.__func__).__code__
        while frame is not None and frame.f_code is not loop:
            frame = frame.f_back
        if frame is None or frame.f_locals.get("self") is not s:
            raise ValueError("did not enter native PD overlap loop")
        del frame
        local = [(q.rid, len(q.origin_input_ids), q.output_ids[0]) for q in wave]
        votes = [None] * 8
        dist.all_gather_object(votes, local, group=s.tp_cpu_group)
        if any(v != local for v in votes):
            raise ValueError("GLM TP wave differs across ranks")
        observe(
            s,
            wave,
            p.tp_rank,
            ModelRunner,
            FullCudaGraphBackend,
            torch,
            int(os.environ["GLM51_PD_STEPS"]),
        )
        result = original(s, running_batch)
        if result is None or [q.rid for q in result.reqs] != list(gate.order):
            raise ValueError(
                "native request-slot or scheduler admission did not accept the complete wave"
            )
        gate.released = True
        return result

    cls._get_new_prebuilt_batch = get_batch


def observe(s, wave, rank, model, graph, torch, steps):
    reqs = {q.rid: q for q in wave}
    stream = s.forward_stream
    window = Window(
        list(reqs),
        rank,
        steps,
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)),
        stream,
    )
    window.start.record(stream)
    window.end.record(stream)
    policy, forward, replay, idle = (
        s.is_disable_overlap_for_batch,
        model.forward,
        graph.replay,
        s.on_idle,
    )
    done = False

    def checked_policy(batch, *args, **kwargs):
        disabled = policy(batch, *args, **kwargs)
        if not done:
            window.policy(batch, disabled)
        return disabled

    def checked_forward(self, forward_batch, *args, **kwargs):
        if done or not forward_batch.forward_mode.is_decode():
            return forward(self, forward_batch, *args, **kwargs)
        if (
            window.launched in (WARM, WARM + steps)
            and torch.cuda.current_stream() != stream
        ):
            raise ValueError("forward stream mismatch")
        window.enter(forward_batch)
        result = forward(self, forward_batch, *args, **kwargs)
        window.leave(result)
        return result

    def checked_replay(self, shape_key, static_forward_batch, **kwargs):
        result = replay(self, shape_key, static_forward_batch, **kwargs)
        if window.current is not None:
            window.replay(shape_key, static_forward_batch)
        return result

    def checked_idle(*args, **kwargs):
        nonlocal done
        if (
            not done
            and window.returned >= OUTPUT - 1
            and all(q.finished() for q in wave)
        ):
            from runtime.virtual_pd_dsa_worker import _publish

            report = window.report(reqs)
            if os.environ.get("GLM51_SM80_KERNELS"):
                from runtime.compat.glm51_sm80 import CAPTURED

                report["sm80_kernel_capture"] = dict(CAPTURED)
            report["hisparse"] = bool(s.enable_hisparse)
            report["gpu_uuid"] = str(
                torch.cuda.get_device_properties(stream.device).uuid
            )
            _publish(
                Path(os.environ["GLM51_PD_RECEIPTS"]) / f"steady-{rank}.json", report
            )
            done = True
        return idle(*args, **kwargs)

    s.is_disable_overlap_for_batch, s.on_idle = checked_policy, checked_idle
    model.forward, graph.replay = checked_forward, checked_replay
