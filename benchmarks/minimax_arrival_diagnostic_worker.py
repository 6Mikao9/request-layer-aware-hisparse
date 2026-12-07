"""Explicit worker-side diagnostics for a profiled MiniMax arrival run.

The commit residual after subtracting restore and agree includes the remaining
control path and probe overhead. Use Nsight's CUDA API trace for event waits.
"""

from contextvars import ContextVar
from functools import wraps
import importlib
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter_ns
from types import MethodType

from benchmarks.minimax_arrival_copy_probe import ASYNC_RESTORE_RANGE, wrap_restore


ENABLE_ENV = "MM_ARRIVAL_DIAGNOSTIC"
RANGE = "hisparse_arrival_measure"
CPU_COPY_RANGE = "hisparse_arrival_cpu_copy"
HANDOFF = "sglang.srt.disaggregation.file_handoff"
_ACTIVE_COMMIT = ContextVar("minimax_arrival_active_commit", default=None)


def _require_profiled_output(cfg):
    events = Path(cfg["events_dir"]).resolve(strict=True)
    if not events.is_dir() or events.name != "arrival-events":
        raise ValueError("arrival diagnostics require the run-owned arrival-events directory")
    plan = json.loads((events.parent / "arrival-plan.json").read_text(encoding="utf-8"))
    if (plan.get("profiled") is not True
            or plan.get("nsight_capture", {}).get("range") != RANGE):
        raise ValueError("arrival diagnostics require an explicitly profiled launch plan")


def _host_nvtx():
    from torch.cuda import nvtx

    return nvtx


def _measure(nvtx, name, clock, call, emit=None):
    handle = nvtx.range_start(name)
    start = clock() if emit is not None else None
    try:
        result = call()
    except BaseException:
        try:
            nvtx.range_end(handle)
        except BaseException:
            # Keep the original exception even if diagnostic cleanup also failed.
            pass
        raise
    end = clock() if emit is not None else None
    nvtx.range_end(handle)
    if emit is not None:
        emit(start, end)
    return result


def _patch_handoff(module):
    if getattr(module, "_arrival_diagnostic_wrapped", False):
        return
    original_commit, original_agree = module.commit, module.agree

    @wraps(original_commit)
    def commit(queue, dreq):
        worker = getattr(queue.scheduler, "_minimax_arrival", None)
        probe = getattr(worker, "_arrival_diagnostic_probe", None)
        if probe is None:
            return original_commit(queue, dreq)
        probe.sequence += 1
        token = _ACTIVE_COMMIT.set((probe, probe.sequence))
        try:
            return probe.measure("commit", lambda: original_commit(queue, dreq))
        finally:
            _ACTIVE_COMMIT.reset(token)

    @wraps(original_agree)
    def agree(group, local, *, dist):
        active = _ACTIVE_COMMIT.get()
        if active is None:
            return original_agree(group, local, dist=dist)
        probe, _ = active
        return probe.measure("agree", lambda: original_agree(group, local, dist=dist))

    module.commit = commit
    module.agree = agree
    module._arrival_diagnostic_wrapped = True


class _WorkerProbe:
    def __init__(self, worker, nvtx, clock):
        self.worker, self.nvtx, self.clock = worker, nvtx, clock
        self.sequence = 0
        self.copy_sequence = 0
        self.controller_emit_failures = 0

    def _emit(self, event, **fields):
        active = _ACTIVE_COMMIT.get()
        sequence = active[1] if active is not None and active[0] is self else None
        self.worker.emit(event, commit_sequence=sequence, **fields)

    def measure(self, stage, call):
        def emit(start, end):
            self._emit("arrival_import_phase_probe", stage=stage, start_ns=start,
                       end_ns=end, host_wall_ns=end - start)

        return _measure(self.nvtx, f"hisparse_arrival_{stage}", self.clock, call, emit)

    def bind(self):
        cache = self.worker.cache
        original = type(cache).restore

        @wraps(original)
        def traced(*args, **kwargs):
            ticket = kwargs.get("cpu_ticket")
            stage = "hisparse_arrival_whole_restore"
            if ticket is not None:
                sequence = getattr(ticket, "_arrival_profile_copy_sequence", None)
                stage = ASYNC_RESTORE_RANGE if sequence is None else f"{ASYNC_RESTORE_RANGE}:{sequence}"
            return _measure(self.nvtx, stage, self.clock,
                            lambda: original(*args, **kwargs))

        def emit(record):
            self._emit(record["event"], **{key: value for key, value in record.items()
                                           if key not in ("event", "rank")})

        cache.restore = MethodType(wrap_restore(traced, emit, clock=self.clock), cache)
        prepare = getattr(cache, "prepare_cpu_main", None)
        if prepare is not None:
            @wraps(prepare)
            def traced_prepare(*args, **kwargs):
                ticket = prepare(*args, **kwargs)
                self.copy_sequence += 1
                sequence = self.copy_sequence
                ticket._arrival_profile_copy_sequence = sequence
                copy = ticket.copy

                @wraps(copy)
                def traced_copy():
                    return _measure(self.nvtx, f"{CPU_COPY_RANGE}:{sequence}", self.clock, copy)

                ticket.copy = traced_copy
                return ticket

            cache.prepare_cpu_main = traced_prepare

    def bind_controller(self, controller, *, runtime=None):
        native = controller.tick
        operating_point = controller.operating_point
        best_throughput = controller._best_throughput
        trace = None

        @wraps(operating_point)
        def record_point(level, obs, per_new, *, max_batch=None):
            point = operating_point(level, obs, per_new, max_batch=max_batch)
            if trace is not None:
                trace["evaluated"].append((level, max_batch, *point))
            return point

        @wraps(best_throughput)
        def record_guard(points, target, ctx):
            chosen = best_throughput(points, target, ctx)
            if trace is not None:
                trace["guard_input"] = target
                trace["guard_output"] = chosen
                trace["guard_points"] = list(points)
            return chosen

        controller.operating_point = record_point
        controller._best_throughput = record_guard

        @wraps(native)
        def tick(obs):
            nonlocal trace
            scheduler_snapshot = None
            if runtime is not None:
                try:
                    scheduler_snapshot = _scheduler_snapshot(self.worker.scheduler, runtime, obs)
                except Exception:
                    # Treat unavailable diagnostics as unknown before running the native tick.
                    pass
            capture = {"evaluated": [], "guard_input": None, "guard_output": None,
                       "guard_points": []}
            trace = capture
            try:
                decision = native(obs)
            finally:
                trace = None
            try:
                self.worker.emit(
                    "arrival_controller_probe",
                    step=obs.step, busy=obs.busy, running=obs.running, waiting=obs.waiting,
                    level=obs.level, tokens=obs.tokens, tokens_used=obs.tokens_used,
                    tokens_peak=obs.tokens_peak, hot_rows=obs.hot_rows,
                    hot_used=obs.hot_used, hot_peak=obs.hot_peak,
                    decision_level=decision.level, decision_tokens=decision.tokens,
                    decision_hot_rows=decision.hot_rows, admission_cap=decision.admission_cap,
                    reason=decision.reason,
                    scheduler_snapshot=scheduler_snapshot,
                    previous_emit_failures=self.controller_emit_failures,
                    **_controller_fields(controller, obs, capture),
                )
            except Exception:
                # An observer error must not interrupt the native TP decision broadcast.
                self.controller_emit_failures += 1
            return decision

        controller.tick = tick

    def bind_runtime_tick(self, runtime):
        native = runtime.tick

        @wraps(native)
        def tick(scheduler, last_batch=None):
            before, pending, enter_ns = None, None, None
            try:
                last = last_batch if last_batch is not None else getattr(scheduler, "last_batch", None)
                last_reqs = getattr(last, "reqs", None)
                pending = runtime.step_ms
                before = dict(
                    last_tick_s=runtime.last_tick, level=runtime.level,
                    running=_running_count(scheduler),
                    last_is_decode=last is not None and last.forward_mode.is_decode(),
                    last_request_count=None if last_reqs is None else len(last_reqs),
                    step_ms_count=len(pending),
                )
                enter_ns = self.clock()
            except Exception:
                pass
            result = native(scheduler, last_batch)
            try:
                return_ns = self.clock()
                after = dict(last_tick_s=runtime.last_tick, level=runtime.level,
                             running=_running_count(scheduler), step_ms_count=len(runtime.step_ms))
                self.worker.emit(
                    "arrival_runtime_tick_probe", clock_scope="host_scheduler_tick",
                    enter_ns=enter_ns, return_ns=return_ns, before=before, after=after,
                    step_ms_consumed=None if before is None else runtime.step_ms is not pending,
                    step_ms_added_count=None if before is None else len(pending) - before["step_ms_count"],
                )
            except Exception:
                # A diagnostic read/write failure must not affect the native result.
                pass
            return result

        runtime.tick = tick


def _running_count(scheduler):
    batch = scheduler.running_batch
    return 0 if batch is None or batch.is_empty() else len(batch.reqs)


def _scheduler_snapshot(scheduler, runtime, obs):
    """Read scheduler state before the decision changes its admission cap."""
    batch = scheduler.running_batch
    running = () if batch is None or batch.is_empty() else batch.reqs
    seen = {req.rid for req in running}
    prealloc = getattr(scheduler, "disagg_decode_prealloc_queue", None)
    transfer = getattr(scheduler, "disagg_decode_transfer_queue", None)
    counts = {}
    # The first queue containing a RID owns its count, as in runtime.observe.
    for name, queue in (
        ("waiting", scheduler.waiting_queue),
        ("held", runtime.held),
        ("fill", (req for _, req in runtime.kv.fills)),
        ("transfer", getattr(transfer, "queue", ())),
        ("retracted", getattr(prealloc, "retracted_queue", ())),
        ("preallocation", getattr(prealloc, "queue", ())),
    ):
        before = len(seen)
        seen.update(getattr(item, "req", item).rid for item in queue)
        counts[name] = len(seen) - before
    chunked = getattr(scheduler, "chunked_req", None) is not None
    steady_fill = runtime.fill_job is not None and runtime.mode == "steady"
    # observe() returns the OR of these predicates. No second coordinator call.
    staging = None if chunked or steady_fill else obs.busy
    consistent_counts = len(running) == obs.running and sum(counts.values()) == obs.waiting
    return dict(max_running_requests=scheduler.max_running_requests,
                stock_max_running_requests=runtime.stock_running,
                busy_components=dict(staging=staging, chunked_prefill=chunked, steady_fill=steady_fill),
                queue_counts=counts if consistent_counts else None)


def _controller_fields(controller, obs, capture):
    # Reconstruct the pressure arithmetic from the same immutable observation.
    cfg = controller.c
    room = max(0, controller.geometry.max_running - obs.running)
    admit = min(obs.waiting, room)
    if obs.waiting_unallocated is None:
        queued_need = obs.waiting_tokens if obs.waiting <= room else obs.waiting_tokens * room / obs.waiting
    else:
        queued_need = sum(obs.waiting_unallocated[:admit])
    need = obs.tokens_used + obs.running * cfg["horizon_steps"] + queued_need
    watermark = cfg["high_watermark"] * obs.tokens
    hot_target = controller._hot_rows_for(obs, obs.running + admit)
    fit = controller.base.coefficients()
    ctx = max(1.0, obs.mean_context)
    evaluated = []
    for level, max_batch, batch, hot_rows, tokens in capture["evaluated"]:
        base_ms = None if fit is None else fit[0] + fit[1] * batch
        offload_ms = controller.cost.offload_ms(controller.config.offloaded(level), batch, ctx)
        total_ms = None if base_ms is None else base_ms + offload_ms
        rate = (1000 * batch / total_ms if batch and base_ms is not None and base_ms > 0
                and total_ms > 0 and isfinite(total_ms) else None)
        evaluated.append(dict(level=level, batch=batch, max_batch=max_batch, hot_rows=hot_rows,
                              tokens=tokens, base_ms=base_ms, offload_ms=offload_ms,
                              predicted_tokens_per_s=rate if rate is None or isfinite(rate) else None))
    return dict(step_ms=obs.step_ms, context_rows=ctx, retracted=obs.retracted,
                admission_room=room, queued_requests_considered=admit,
                queued_need_rows=queued_need, logical_need_rows=need,
                logical_watermark_rows=watermark, hot_target_rows=hot_target,
                pressure=(obs.retracted > 0 or need > watermark or hot_target > obs.hot_rows),
                base_intercept_ms=None if fit is None else fit[0],
                base_slope_ms_per_request=None if fit is None else fit[1],
                min_gain=cfg["min_gain"], evaluated_operating_points=evaluated,
                guard_input=capture["guard_input"], guard_output=capture["guard_output"],
                guard_points=capture["guard_points"])


def install(*, env=None, worker_cls=None, import_module=importlib.import_module,
            nvtx_factory=_host_nvtx, clock=perf_counter_ns):
    """Install explicitly from diagnostic sitecustomize; no CUDA work at install."""
    env = os.environ if env is None else env
    if env.get(ENABLE_ENV) != "1":
        return False
    if worker_cls is None:
        from benchmarks.minimax_arrival_worker import Worker

        worker_cls = Worker
    if getattr(worker_cls, "_arrival_diagnostic_wrapped", False):
        return True
    native = worker_cls.__init__

    @wraps(native)
    def init(self, scheduler, cfg, cache):
        _require_profiled_output(cfg)
        native(self, scheduler, cfg, cache)
        probe = _WorkerProbe(self, nvtx_factory(), clock)
        _patch_handoff(import_module(HANDOFF))
        self._arrival_diagnostic_probe = probe
        probe.bind()
        if getattr(self, "rank", None) == 0 and getattr(scheduler, "enable_hisparse", False):
            from runtime.elastic_device import _runtime

            runtime = _runtime()
            if runtime is None:
                raise RuntimeError("MiniMax arrival controller probe requires the bound elastic runtime")
            probe.bind_controller(runtime.controller, runtime=runtime)
            probe.bind_runtime_tick(runtime)

    worker_cls.__init__ = init
    worker_cls._arrival_diagnostic_wrapped = True
    return True
