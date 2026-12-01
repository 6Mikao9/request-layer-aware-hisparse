import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks import minimax_arrival_diagnostic_worker as diagnostic
from runtime.elastic_policy import Controller, Decision, Observation
from runtime.test_elastic_policy import config, geometry, obs as policy_obs


def test_controller_uses_existing_observation_and_preserves_decision_and_exception():
    records, received = [], []
    result = Decision(1, 2048, 512, 3, "frozen reason")
    obs = Observation(step=16, level=0, tokens=1024, tokens_used=800, tokens_peak=910,
                      hot_rows=256, hot_used=120, hot_peak=192, running=3,
                      mean_context=1024, waiting=2, waiting_tokens=3000, busy=True)

    def native(observation):
        received.append(observation)
        if observation is None:
            raise ValueError("native tick failed")
        return result

    controller = Controller(config(), geometry())
    controller.tick = native
    worker = NS(emit=lambda event, **fields: records.append(dict(event=event, **fields)))
    probe = diagnostic._WorkerProbe(worker, None, None)
    probe.bind_controller(controller)
    assert controller.tick(obs=obs) is result and received[0] is obs
    assert len(records) == 1
    assert records[0]["event"] == "arrival_controller_probe"
    assert records[0]["busy"] is True and records[0]["step_ms"] is None
    assert records[0]["decision_level"] == 1 and records[0]["reason"] == "frozen reason"
    assert records[0]["evaluated_operating_points"] == []
    with pytest.raises(ValueError, match="native tick failed"):
        controller.tick(None)
    assert len(records) == 1

    def emit_error(*args, **kwargs):
        raise OSError("diagnostic file")

    worker.emit = emit_error
    assert controller.tick(obs) is result and probe.controller_emit_failures == 1


def test_controller_probe_explains_guard_hold_without_observing_twice():
    cfg = config(profile={"base_ms": [10.0, 2.0], "fixed_us": 4000.0})
    control = Controller(cfg, geometry())
    controller = Controller(cfg, geometry())
    observation = policy_obs(tokens_used=94, tokens_peak=96, tokens=controller.capacity(0, 32),
                             running=4, waiting=2, waiting_tokens=800,
                             waiting_unallocated=(20, 20), step_ms=18.0)
    records = []
    probe = diagnostic._WorkerProbe(NS(emit=lambda event, **fields: records.append(fields)), None, None)
    probe.bind_controller(controller)
    assert controller.tick(observation) == control.tick(observation)
    assert vars(controller.base) == vars(control.base)
    record, = records
    assert record["step_ms"] == 18.0 and record["running"] == 4
    assert record["queued_need_rows"] == 40 and record["logical_need_rows"] == 142
    assert record["pressure"] is True
    assert record["base_intercept_ms"] == 10.0 and record["base_slope_ms_per_request"] == 2.0
    assert record["guard_input"][0] > 0 and record["guard_output"][0] == record["decision_level"] == 0
    for point in record["evaluated_operating_points"]:
        assert point["base_ms"] == 10 + 2 * point["batch"]
        if point["batch"]:
            assert point["predicted_tokens_per_s"] == pytest.approx(
                1000 * point["batch"] / (point["base_ms"] + point["offload_ms"]))
    assert record["evaluated_operating_points"][-1]["offload_ms"] > 0


def test_controller_probe_reads_same_tick_scheduler_state_without_changing_it():
    active, waiting, held, fill, transferring, retracted, head = [NS(rid=str(i)) for i in range(7)]
    scheduler = NS(
        max_running_requests=32, running_batch=NS(reqs=[active], is_empty=lambda: False),
        waiting_queue=[active, waiting], chunked_req=None,
        disagg_decode_transfer_queue=NS(queue=[NS(req=fill), NS(req=transferring)]),
        disagg_decode_prealloc_queue=NS(queue=[NS(req=retracted), NS(req=head)],
                                      retracted_queue=[NS(req=retracted)]),
    )
    runtime = NS(stock_running=64, held=[held], kv=NS(fills=[(None, held), (None, fill)]),
                 mode="steady", fill_job=None)
    obs = policy_obs(running=1, waiting=6, busy=True)
    decision = Decision(0, 128, 32, 34, "hold")
    records = []
    worker = NS(scheduler=scheduler, emit=lambda event, **fields: records.append(fields))
    controller = Controller(config(), geometry())
    controller.tick = lambda _: decision
    diagnostic._WorkerProbe(worker, None, None).bind_controller(controller, runtime=runtime)
    assert controller.tick(obs) is decision
    assert scheduler.max_running_requests == 32
    snapshot = records[-1]["scheduler_snapshot"]
    assert snapshot == dict(
        max_running_requests=32, stock_max_running_requests=64,
        busy_components=dict(staging=True, chunked_prefill=False, steady_fill=False),
        queue_counts=dict(waiting=1, held=1, fill=1, transfer=1, retracted=1, preallocation=1),
    )

    scheduler.chunked_req = waiting
    runtime.fill_job = object()
    scheduler.waiting_queue.append(NS(rid="late"))
    assert controller.tick(obs) is decision
    snapshot = records[-1]["scheduler_snapshot"]
    assert snapshot["busy_components"] == dict(staging=None, chunked_prefill=True, steady_fill=True)
    assert snapshot["queue_counts"] is None

    scheduler.chunked_req = runtime.fill_job = None
    assert controller.tick(replace(obs, waiting=7, busy=False)) is decision
    assert records[-1]["scheduler_snapshot"]["busy_components"]["staging"] is False
    del scheduler.running_batch
    assert controller.tick(obs) is decision
    assert records[-1]["scheduler_snapshot"] is None


def test_runtime_tick_probe_records_host_bounds_and_native_sample_consumption():
    records, calls = [], []
    scheduler = NS(running_batch=NS(is_empty=lambda: False, reqs=[1, 2]),
                   last_batch=NS(forward_mode=NS(is_decode=lambda: False), reqs=[0]))
    last = NS(forward_mode=NS(is_decode=lambda: True), reqs=[1, 2, 3])
    runtime = NS(last_tick=1.0, level=0, step_ms=[13.0])
    result = object()

    def native(scheduler_arg, batch_arg):
        calls.append((scheduler_arg, batch_arg))
        runtime.last_tick += 1.0
        if batch_arg is not None:
            runtime.step_ms.append(1000.0)
            runtime.step_ms = []
            runtime.level += 1
            batch_arg.reqs.clear()
        return result

    runtime.tick = native
    clock = iter((100, 120, 130, 140))
    probe = diagnostic._WorkerProbe(NS(emit=lambda event, **fields: records.append((event, fields))),
                                    None, lambda: next(clock))
    probe.bind_runtime_tick(runtime)
    assert runtime.tick(scheduler, last) is result
    assert calls == [(scheduler, last)]
    event, row = records[-1]
    assert event == "arrival_runtime_tick_probe" and row["clock_scope"] == "host_scheduler_tick"
    assert (row["enter_ns"], row["return_ns"]) == (100, 120)
    assert row["before"] == dict(last_tick_s=1.0, level=0, running=2, last_is_decode=True,
                                 last_request_count=3, step_ms_count=1)
    assert row["after"] == dict(last_tick_s=2.0, level=1, running=2, step_ms_count=0)
    assert row["step_ms_added_count"] == 1 and row["step_ms_consumed"] is True
    assert runtime.tick(scheduler) is result
    row = records[-1][1]
    assert row["before"]["last_is_decode"] is False and row["before"]["last_request_count"] == 1
    assert row["step_ms_added_count"] == 0 and row["step_ms_consumed"] is False


def test_runtime_tick_probe_errors_do_not_mask_native_result_or_failure():
    calls = []
    runtime = NS(last_tick=None, level=0, step_ms=[])

    def native(scheduler, last_batch):
        calls.append(scheduler)
        if scheduler is None:
            raise RuntimeError("native exception")
        return "native result"

    def failed_emit(*args, **kwargs):
        raise OSError("diagnostic output")

    runtime.tick = native
    probe = diagnostic._WorkerProbe(NS(emit=failed_emit), None, lambda: 10)
    probe.bind_runtime_tick(runtime)
    scheduler = NS(running_batch=None)
    assert runtime.tick(scheduler) == "native result"
    assert runtime.tick(object()) == "native result"
    with pytest.raises(RuntimeError, match="native exception"):
        runtime.tick(None)
    assert len(calls) == 3


def fixture(tmp_path, *, profiled, cpu_ticket=None):
    events = tmp_path / "arrival-events"
    events.mkdir()
    (tmp_path / "arrival-plan.json").write_text(json.dumps(
        dict(profiled=profiled, nsight_capture=dict(range=diagnostic.RANGE))),
        encoding="utf-8")
    records, calls = [], []
    result = object()

    class Cache:
        def restore(self, *args, **kwargs):
            assert kwargs.get("cpu_ticket") is cpu_ticket
            calls.append("restore")
            return result

    class Worker:
        def __init__(self, scheduler, cfg, cache):
            calls.append("init")
            self.cache = cache

        def emit(self, event, **kwargs):
            records.append(dict(event=event, **kwargs))

    def agree(group, local, *, dist):
        calls.append("agree")

    def commit(queue, dreq):
        cache = queue.scheduler._minimax_arrival.cache
        main = NS(k_buffer=[torch.empty(1)])
        value = cache.restore({"rid": "private"}, 0, [55], main, None, torch.tensor([40, 41]),
                              None, readback=False,
                              **({} if cpu_ticket is None else {"cpu_ticket": cpu_ticket}))
        handoff.agree(None, None, dist=None)
        return value

    handle = iter(range(10))
    stamps = iter(range(100, 300))

    def begin(name):
        index = next(handle)
        calls.append(("begin", index, name))
        return index

    nvtx = NS(range_start=begin, range_end=lambda index: calls.append(("end", index)))
    handoff = NS(commit=commit, agree=agree)
    return NS(cfg=dict(events_dir=str(events)), Worker=Worker, Cache=Cache, calls=calls,
              records=records, handoff=handoff, nvtx=nvtx, result=result, clock=lambda: next(stamps),
              install=dict(worker_cls=Worker, import_module=lambda name: handoff,
                           nvtx_factory=lambda: nvtx, clock=lambda: next(stamps)))


def test_disabled_never_patches_native_and_clean_output_is_rejected(tmp_path):
    f = fixture(tmp_path, profiled=False)
    original = f.Worker.__init__
    assert not diagnostic.install(env={}, **f.install)
    assert f.Worker.__init__ is original
    assert diagnostic.install(env={diagnostic.ENABLE_ENV: "1"}, **f.install)
    assert f.calls == []  # Host NVTX and worker initialization are deferred.
    with pytest.raises(ValueError, match="explicitly profiled"):
        f.Worker(None, f.cfg, f.Cache())
    assert not f.calls and not f.records


def test_diagnostic_scopes_and_opaque_join_key(tmp_path):
    f = fixture(tmp_path, profiled=True)
    settings = dict(env={diagnostic.ENABLE_ENV: "1"}, **f.install)
    assert diagnostic.install(**settings) and diagnostic.install(**settings)
    scheduler = NS()
    scheduler._minimax_arrival = f.Worker(scheduler, f.cfg, f.Cache())
    assert f.handoff.commit(NS(scheduler=scheduler), object()) is f.result
    assert f.calls == [
        "init", ("begin", 0, "hisparse_arrival_commit"),
        ("begin", 1, "hisparse_arrival_whole_restore"), "restore", ("end", 1),
        ("begin", 2, "hisparse_arrival_agree"), "agree", ("end", 2), ("end", 0),
    ]
    geometry, agree, commit = f.records
    assert geometry["event"] == "arrival_cpu_main_copy_probe" and geometry["longest_run"] == 2
    assert [agree["stage"], commit["stage"]] == ["agree", "commit"]
    assert all(row["commit_sequence"] == 1 for row in f.records)
    assert all("rank" not in row for row in f.records)
    assert "private" not in json.dumps(f.records)
    assert commit["start_ns"] < geometry["start_ns"] <= geometry["end_ns"] < commit["end_ns"]


def test_async_ticket_uses_separate_restore_scope(tmp_path):
    f = fixture(tmp_path, profiled=True, cpu_ticket=object())
    diagnostic.install(env={diagnostic.ENABLE_ENV: "1"}, **f.install)
    scheduler = NS()
    scheduler._minimax_arrival = f.Worker(scheduler, f.cfg, f.Cache())
    assert f.handoff.commit(NS(scheduler=scheduler), object()) is f.result
    names = [call[2] for call in f.calls if isinstance(call, tuple) and call[0] == "begin"]
    assert names == ["hisparse_arrival_commit", "hisparse_arrival_async_commit_restore",
                     "hisparse_arrival_agree"]
    assert f.records[0]["timing_scope"] == "commit_restore_excluding_prior_async_cpu_main_copy"


def test_background_cpu_copy_range_is_paired_and_never_emits_worker_io():
    scheduler = get_ident()
    calls, records, clocks = [], [], []
    cpu = torch.tensor([2, 3])
    main = NS(k_buffer=[torch.empty(1)])

    class Cache:
        def prepare_cpu_main(self):
            ticket = NS()

            def copy():
                calls.append(("native_copy", get_ident()))
                return ticket

            ticket.copy = copy
            return ticket

        def restore(self, *args, **kwargs):
            assert get_ident() == scheduler and kwargs["cpu_ticket"] is ticket
            return "committed"

    def emit(event, **fields):
        assert get_ident() == scheduler
        records.append(event)

    def clock():
        assert get_ident() == scheduler
        clocks.append(True)
        return len(clocks)

    def begin(label):
        calls.append((label, get_ident()))
        return label

    def end(label):
        calls.append((f"end:{label}", get_ident()))

    worker = NS(cache=Cache(), emit=emit)
    diagnostic._WorkerProbe(worker, NS(range_start=begin, range_end=end), clock).bind()
    ticket = worker.cache.prepare_cpu_main()
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(ticket.copy).result(timeout=3) is ticket
    assert not clocks and not records
    assert worker.cache.restore({}, 0, [], main, None, cpu, None, cpu_ticket=ticket) == "committed"
    background = calls[0][1]
    assert background != scheduler
    assert calls == [
        ("hisparse_arrival_cpu_copy:1", background), ("native_copy", background),
        ("end:hisparse_arrival_cpu_copy:1", background),
        ("hisparse_arrival_async_commit_restore:1", scheduler),
        ("end:hisparse_arrival_async_commit_restore:1", scheduler),
    ]
    assert len(clocks) == 2 and records == ["arrival_cpu_main_copy_probe"]


def test_native_error_survives_nvtx_close_and_agree_scope_resets(tmp_path):
    f = fixture(tmp_path, profiled=True)

    def failed_agree(group, local, *, dist):
        raise ValueError("native vote failed")

    def failed_close(handle):
        raise RuntimeError("trace close failed")

    f.handoff.agree = failed_agree
    f.nvtx.range_end = failed_close
    diagnostic.install(env={diagnostic.ENABLE_ENV: "1"}, **f.install)
    scheduler = NS()
    scheduler._minimax_arrival = f.Worker(scheduler, f.cfg, f.Cache())
    # Let restore succeed so the actual vote is the first failing operation.
    close = f.nvtx.range_end
    f.nvtx.range_end = lambda index: None if index == 1 else close(index)
    with pytest.raises(ValueError, match="native vote failed"):
        f.handoff.commit(NS(scheduler=scheduler), object())
    assert diagnostic._ACTIVE_COMMIT.get() is None
    with pytest.raises(ValueError, match="native vote failed"):
        f.handoff.agree(None, None, dist=None)
    assert [row["event"] for row in f.records] == ["arrival_cpu_main_copy_probe"]
