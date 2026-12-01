import json
import sys
from contextlib import nullcontext
from io import StringIO
from types import SimpleNamespace as NS

import pytest

from benchmarks import minimax_arrival_run as mod
from benchmarks.minimax_arrival_run import (
    graph_proof, graph_qualified, host_preflight, pressure_precheck, pressure_reference,
)


def test_pressure_reference_binds_pinned_source_mode_and_bytes(tmp_path):
    receipt = dict(source_bank_sha256="source", capsule_sha256="capsule", wave_identity="wave",
                   fixed_kv_budget_bytes=12, graph_buckets=[1, 2], warmup_s=60, measured_s=120,
                   drain_s=180, pin_arrival_staging=True, pinned_source_bank_bytes_per_rank=16,
                   contiguous_arrival_copy=False)
    ref = dict(receipt, schema="minimax-arrival-pressure-evidence-v1",
               source_series="D", eligible_rates=[2])
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(ref), encoding="utf-8")
    assert pressure_reference(path, receipt) == ref
    assert pressure_reference(path, dict(receipt, cpu_main_copy_max_runs=0)) == ref
    assert pressure_reference(path, dict(receipt, arrival_http_workers=256)) == ref
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, arrival_http_workers=1024))
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, cpu_main_copy_max_runs=64))
    with_runs = dict(ref, cpu_main_copy_max_runs=64)
    path.write_text(json.dumps(with_runs), encoding="utf-8")
    assert pressure_reference(path, dict(receipt, cpu_main_copy_max_runs=64)) == with_runs
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, receipt)
    path.write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, contiguous_arrival_copy=True))
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, pin_arrival_staging=False,
                                      pinned_source_bank_bytes_per_rank=0))
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, pinned_source_bank_bytes_per_rank=15))
    del ref["pin_arrival_staging"], ref["pinned_source_bank_bytes_per_rank"]
    path.write_text(json.dumps(ref), encoding="utf-8")
    with pytest.raises(ValueError, match="matched measured"):
        pressure_reference(path, dict(receipt, pin_arrival_staging=False,
                                      pinned_source_bank_bytes_per_rank=0))


def test_qualification_requires_multiple_actual_batches_and_all_rank_agreement(tmp_path):
    def write(rank, rows):
        path = tmp_path / f"arrival-rank-{rank}.jsonl"
        path.write_text(json.dumps(dict(event="decode_histogram", time_ns=123, rows=rows)) + "\n")

    graph1 = [1, 1, True, False, 125]
    graph3 = [3, 4, True, False, 7]
    for rank in range(8):
        write(rank, [graph1])
    assert not graph_qualified(graph_proof(tmp_path), variable=True)
    for rank in range(8):
        write(rank, [graph1, graph3])
    assert graph_qualified(graph_proof(tmp_path), variable=True)
    write(7, [graph1, [3, 4, True, False, 6]])
    assert not graph_qualified(graph_proof(tmp_path), variable=True)
    write(7, [graph1, [3, 2, True, False, 7]])
    with pytest.raises(ValueError, match="actual batch"):
        graph_proof(tmp_path)


def test_verified_overload_control_reference_stays_overloaded(tmp_path):
    receipt = dict.fromkeys(mod.PRESSURE_REFERENCE_KEYS, "identity")
    receipt.update(pin_arrival_staging=True, pinned_source_bank_bytes_per_rank=16,
                   contiguous_arrival_copy=True, cpu_main_copy_max_runs=0, async_cpu_main=False,
                   arrival_http_workers=1024)
    point = dict(control_eligible=True, measurement_verified=True, mechanism_verified=True,
                 drain_verified=True, qualification_verified=True,
                 throughput_status="verified_overload", steady_tokens_s=None, target_rps=1.5)
    ref = dict(receipt, schema="minimax-arrival-pressure-evidence-v2", source_series="D",
               eligible_rates=[1.5], point=point, evidence_sha256={"private_trace": "a" * 64})
    path = tmp_path / "reference.json"

    def check(candidate):
        path.write_text(json.dumps(candidate), encoding="utf-8")
        return pressure_reference(path, receipt)

    assert check(ref)["point"]["steady_tokens_s"] is None
    for change in (dict(mechanism_verified=False), dict(drain_verified=False),
                   dict(steady_tokens_s=512), dict(throughput_status="invalid")):
        with pytest.raises(ValueError, match="v2 controls"):
            check(dict(ref, point=dict(point, **change)))
    with pytest.raises(ValueError, match="matched measured"):
        check(dict(ref, profiled=True))


def test_memory_gate_checks_cgroup_even_when_node_has_headroom():
    snapshot = dict(MemAvailable_bytes=140, visible_cgroup_v2=[
        dict(limit_bytes=None, current_bytes=10), dict(limit_bytes=100, current_bytes=25)])
    host_preflight(snapshot, 75)
    with pytest.raises(RuntimeError, match="headroom"):
        host_preflight(snapshot, 76)


def test_dispatch_preflight_checks_inherited_fds_and_ancestor_pid_limit(monkeypatch, tmp_path):
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self/fd").mkdir(parents=True)
    for fd in range(4):
        (proc / "self/fd" / str(fd)).touch()
    (proc / "self/cgroup").write_text("0::/slice/job\n")
    for path, maximum, usage in ((cgroup / "slice/job", "max", 3), (cgroup / "slice", "1250", 20)):
        path.mkdir(parents=True, exist_ok=True)
        (path / "pids.max").write_text(maximum)
        (path / "pids.current").write_text(str(usage))
    monkeypatch.setitem(sys.modules, "resource", NS(RLIMIT_NOFILE=7, RLIM_INFINITY=-1,
                                                   getrlimit=lambda _: (1024, 4096)))
    enough = mod.dispatch_resources(800, proc=proc, cgroups=cgroup)
    mod.dispatch_preflight(enough)
    short_fd = mod.dispatch_resources(960, proc=proc, cgroups=cgroup)
    with pytest.raises(RuntimeError, match="RLIMIT_NOFILE has 1020 free; 1088 required"):
        mod.dispatch_preflight(short_fd)
    monkeypatch.setitem(sys.modules, "resource", NS(RLIMIT_NOFILE=7, RLIM_INFINITY=-1,
                                                   getrlimit=lambda _: (4096, 4096)))
    short_pids = mod.dispatch_resources(1000, proc=proc, cgroups=cgroup)
    with pytest.raises(RuntimeError, match="pids.max has 1230 free; 1256 required"):
        mod.dispatch_preflight(short_pids)


def test_pressure_gate_rejects_T0_transient_and_inconsistent_rank_state(tmp_path):
    from runtime.elastic_kv import RESIDENT, OFFLOADED
    ns = 1_000_000_000
    timing = dict(origin_ns=0, current_time_ns=60 * ns)

    def evidence(layers, *, rank7=None, fraction=1):
        for rank in range(8):
            off = layers if rank != 7 or rank7 is None else rank7
            rows = [dict(event="layer_state", time_ns=40 * ns,
                         layers=[OFFLOADED if i in off else RESIDENT for i in range(60)])]
            if rank == 0:
                rows += [dict(event="sample", time_ns=50 * ns + i * ns // 5,
                              active=40, offloaded_layers=len(layers) if i < 51 * fraction else 0)
                         for i in range(51)]
            (tmp_path / f"arrival-rank-{rank}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows))

    evidence([])
    assert not pressure_precheck(tmp_path, timing)["eligible"]
    evidence([1, 3, 5])
    assert pressure_precheck(tmp_path, timing)["eligible"]
    evidence([1, 3, 5], rank7=[1, 2, 3])
    assert not pressure_precheck(tmp_path, timing)["eligible"]
    evidence([1, 3, 5], fraction=0.5)
    assert not pressure_precheck(tmp_path, timing)["eligible"]


def test_point_drain_waits_for_a_sample_after_the_last_client_completion(monkeypatch, tmp_path):
    now, samples = 0, []
    plan = {"arrivals": [0]}
    request = dict(sent_ns=100, successful=True, completed_ns=200)
    trace = dict(precheck_skipped=False, requests=[request], drained=True)

    def sleep(seconds):
        nonlocal now
        now += seconds

    def drained(_events, *, not_before_ns):
        samples.append(not_before_ns)
        return now >= 0.2

    monkeypatch.setattr(mod.time, "monotonic", lambda: now)
    monkeypatch.setattr(mod.time, "sleep", sleep)
    monkeypatch.setattr(mod, "drained", drained)
    assert mod.point_drain(tmp_path, trace, plan)["complete"]
    assert samples == [200, 200, 200]
    samples.clear()
    assert not mod.point_drain(tmp_path, dict(trace, drained=False), plan)["complete"]
    assert not samples


@pytest.mark.parametrize("arm", ["A", "D", "R"])
def test_formal_graph_uses_only_interior_intervals(monkeypatch, tmp_path, arm):
    ns = mod.NS
    monkeypatch.setattr(mod, "summarize", lambda *args, **kwargs: dict(
        arm=arm, stable=True, steady_tokens_s=1.0, reasons=[]))
    streams = {}
    for rank in range(8):
        def row(event, stamp, **fields):
            return dict(event=event, time_ns=stamp * ns, rank=rank, **fields)

        events = [row("layer_state", 0, layers=[] if arm == "A" else [0] + [1] * 59)]
        for stamp in range(6):
            inside = stamp in (2, 3)
            launch = [2, 2 if inside else None, inside, not inside, 1]
            events.append(row("decode_histogram", stamp, rows=[launch]))
            if rank == 0:
                events.append(row("sample", stamp, active=2, server_queued=0, level=int(arm != "A"),
                                  offloaded_layers=int(arm != "A")))
        streams[rank] = events
    monkeypatch.setattr(mod, "telemetry", lambda path: streams[int(path.stem.rsplit("-", 1)[1])])
    trace = dict(measured=dict(start_ns=2 * ns, end_ns=3 * ns))
    assert mod.formal_point(trace, tmp_path, warmup_ns=2 * ns, window_ns=ns)["stable"]
    streams[7] = [row for row in streams[7] if row["time_ns"] != 3 * ns]
    point = mod.formal_point(trace, tmp_path, warmup_ns=2 * ns, window_ns=ns)
    assert not point["stable"]
    assert point["reasons"] == ["missing_measured_full_graph_or_overlap_evidence"]
    assert point["steady_tokens_s"] is None


@pytest.mark.parametrize("worker_start_failure", [False, True])
def test_drain_failure_preserves_previous_eligible_prefix(monkeypatch, tmp_path, worker_start_failure):
    plans = [dict(target_rps=1.5, arrivals=[0]), dict(target_rps=2, arrivals=[0])]
    receipt = dict.fromkeys(mod.PRESSURE_REFERENCE_KEYS, "pinned")
    receipt.update(source_bank_sha256="source", pinned_source_bank_bytes_per_rank=16,
                   pin_arrival_staging=True, contiguous_arrival_copy=False, numerical_status="performance-only",
                   cpu_main_copy_max_runs=0, async_cpu_main=False, arrival_http_workers=1024,
                   host_stage_and_pool_bytes_all_ranks=99)
    qualification = dict(arrivals=[None] * 16)
    state = dict(out=tmp_path, events=tmp_path, receipt=receipt, cmd=[], env={}, inputs={}, first={},
                 qualification=qualification, plans=plans)
    monkeypatch.setattr(mod, "prepare", lambda *_: state)
    monkeypatch.setattr(mod.steady, "host_snapshot", lambda: {})
    monkeypatch.setattr(mod, "host_preflight", lambda *_: None)
    monkeypatch.setattr(mod, "urlopen", lambda *args, **kwargs: StringIO("{}"))
    monkeypatch.setattr(mod, "qualified", lambda *_: True)
    monkeypatch.setattr(mod, "drained", lambda *_: True)
    monkeypatch.setattr(mod, "graph_proof", lambda *_: [])
    monkeypatch.setattr(mod, "graph_qualified", lambda *args, **kwargs: True)

    def offer(_url, plan, *args, out, **kwargs):
        out.mkdir()
        if plan is qualification:
            assert kwargs["workers"] == 16
            return dict(drained=True, successful_requests=16)
        assert kwargs["workers"] == 1024
        trace = dict(precheck_skipped=False, precheck_receipt=dict(eligible=True))
        if worker_start_failure and plan is plans[1]:
            trace["dispatch_failure"] = dict(error_type="RuntimeError", ordinal=0)
        return trace

    monkeypatch.setattr(mod, "offer", offer)
    monkeypatch.setattr(mod, "point_drain", lambda _events, _trace, plan: dict(complete=plan is plans[0]))
    monkeypatch.setattr(mod, "formal_point", lambda *args, **kwargs: dict(
        stable=True, steady_tokens_s=1.0, reasons=[], pressure=dict(selection_pressure_eligible=True)))
    runner = NS(base=NS(service=lambda *_: nullcontext()))
    args = NS(execute=True, port=18000, series="D", warmup_seconds=60, measure_seconds=120)
    message = "HTTP worker start failed" if worker_start_failure else "failed to drain"
    with pytest.raises(RuntimeError, match=message):
        mod.run(args, runner)
    first, second = tmp_path / "point-00", tmp_path / "point-01"
    assert mod.pressure_reference(first / "arrival-pressure-eligible-prefix.json", receipt)["eligible_rates"] == [1.5]
    assert not (second / "arrival-pressure-eligible-prefix.json").exists()
    drain = json.loads((second / "drain-receipt.json").read_text())
    assert drain["complete"] is False
    if worker_start_failure:
        assert drain["dispatch_failure"] == dict(error_type="RuntimeError", ordinal=0)
        assert not (second / "summary.json").exists()
        assert json.loads((tmp_path / "arrival-incomplete.json").read_text())["reason"] == (
            "client_dispatch_worker_start_failed")
    else:
        assert json.loads((second / "summary.json").read_text())["reasons"] == ["point_drain_not_verified"]


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("report_rates", [(3,), (2, 3)])
def test_control_replays_warmup_only_and_reports_predeclared_rates(monkeypatch, tmp_path, failed, report_rates):
    from benchmarks.test_minimax_arrival_history_evidence import record, skip_warmup

    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    _, qualification, plans = record(fixture_dir, rates=(1, 2, 3))
    trace, drain = skip_warmup(fixture_dir, plans[0])
    trace.update(arm="R", precheck_receipt=dict(eligible=False, reason=mod.REPLAY_STOP))
    if failed:
        drain["server_empty"] = False
    output = tmp_path / "control"
    output.mkdir()
    receipt = dict(host_stage_and_pool_bytes_all_ranks=1, source_bank_sha256="source",
                   numerical_status="performance-only")
    history_only_rates = [plan["target_rps"] for plan in plans if plan["target_rps"] not in report_rates]
    state = dict(out=output, events=fixture_dir / "arrival-events", receipt=receipt,
                 cmd=[], env={}, inputs={}, first={}, qualification=qualification,
                 plans=plans, history_only_rates=history_only_rates, warmup_only_indices={0})
    monkeypatch.setattr(mod, "prepare", lambda *_: state)
    monkeypatch.setattr(mod.steady, "host_snapshot", lambda: {})
    monkeypatch.setattr(mod, "host_preflight", lambda *_: None)
    monkeypatch.setattr(mod, "urlopen", lambda *args, **kwargs: StringIO("{}"))
    monkeypatch.setattr(mod, "qualified", lambda *_: True)
    monkeypatch.setattr(mod, "drained", lambda *_: True)
    monkeypatch.setattr(mod, "graph_proof", lambda *_: [])
    monkeypatch.setattr(mod, "graph_qualified", lambda *args, **kwargs: True)

    def offer(_url, plan, *args, out, warmup_gate=None, **kwargs):
        out.mkdir()
        if plan is qualification:
            assert warmup_gate is None
            return dict(drained=True, successful_requests=16)
        if plan is plans[0]:
            assert warmup_gate({}) == trace["precheck_receipt"]
            return trace
        assert plan in plans[1:] and warmup_gate is None
        return dict(precheck_skipped=False, target_rps=plan["target_rps"])

    monkeypatch.setattr(mod, "offer", offer)
    monkeypatch.setattr(mod, "point_drain", lambda _events, _trace, plan: drain if plan is plans[0]
                        else dict(complete=True))
    monkeypatch.setattr(mod, "formal_point", lambda value, *args, **kwargs: dict(target_rps=value["target_rps"]))
    runner = NS(base=NS(service=lambda *_: nullcontext()))
    args = NS(execute=True, port=18000, series="R", warmup_seconds=6, measure_seconds=24)
    if failed:
        with pytest.raises(ValueError, match="scheduler drain"):
            mod.run(args, runner)
        assert not (output / "point-01").exists()
        return

    mod.run(args, runner)
    result = json.loads((output / "arrival-complete.json").read_text())
    assert [point["target_rps"] for point in result["history_points"]] == history_only_rates
    history = result["history_points"][0]
    assert (history["kind"], history["offered_requests"], history["history_only"]) == ("warmup_only", 6, True)
    assert [point["target_rps"] for point in result["points"]] == list(report_rates)
    assert not (output / "point-00" / "summary.json").exists()
def test_independent_resident_mode_is_opt_in_a_only():
    from types import SimpleNamespace
    from benchmarks.minimax_arrival_run import independent_resident_mode

    args = SimpleNamespace(arm="A", series="A", pressure_reference=None,
                           history_reference=None, independent_resident_capacity=True)
    assert independent_resident_mode(args)
    args.history_reference = "paired.json"
    with pytest.raises(ValueError, match="no D comparison"):
        independent_resident_mode(args)
    args.history_reference = None
    args.arm, args.series = "D", "R"
    with pytest.raises(ValueError, match="requires A"):
        independent_resident_mode(args)
    args.arm, args.series = "A", "A"
    args.independent_resident_capacity = False
    with pytest.raises(ValueError, match="require D pressure"):
        independent_resident_mode(args)
