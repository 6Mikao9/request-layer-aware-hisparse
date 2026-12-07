from hashlib import sha256
import json

import pytest

from benchmarks.minimax_arrival_control_evidence import NS, classify, rebuild


def fixture(*, overloaded=False, transition=False, resident=False):
    origin = NS
    rows = []
    delay = 12 * NS if overloaded else NS // 2
    for i in range(30):
        scheduled = origin + i * NS
        done = scheduled + delay
        rows.append(dict(scheduled_ns=scheduled, sent_ns=scheduled, received_ns=scheduled,
                         completed_ns=done, successful=True, events=[[done, 512]]))
    start, stop, deadline = origin + 6 * NS, origin + 30 * NS, origin + 50 * NS
    trace = dict(schema="minimax-arrival-trace-v1", arm="D", target_rps=1,
                 precheck_skipped=False, decode_tokens_per_request=512,
                 offer=dict(start_ns=origin, end_ns=stop),
                 measured=dict(start_ns=start, end_ns=stop),
                 effective_offer_end_ns=stop, effective_drain_deadline_ns=deadline,
                 decode_only=True, boundary_tokens_excluded=True,
                 requests=rows, planned_requests=30, drained=True)
    preparation = dict(schema="minimax-arrival-preparation-v1", series="D", rates=[1],
                       warmup_s=6, measured_s=24, drain_s=20, graph_buckets=[8])
    drain = dict(complete=True, client_complete=True, server_empty=True, expected_requests=30,
                 successful_requests=30, last_completion_ns=rows[-1]["completed_ns"])
    events = {}
    for rank in range(8):
        def event(kind, at, **fields):
            return dict(rank=rank, time_ns=at, event=kind, **fields)

        mask = [1] * 60 if resident else [0] * 8 + [1] * 52
        samples = [event("qualified", 0, sources=16), event("layer_state", 0, layers=mask)]
        for tick in range(2, 87):
            at = tick * NS // 2
            if transition and tick == 22:
                mask = [0] * 16 + [1] * 44
                samples.append(event("layer_state", at, layers=mask))
            samples.append(event("decode_histogram", at, rows=[[8, 8, True, False, 12]]))
            if rank == 0:
                samples.append(event("sample", at, active=8 if at < drain["last_completion_ns"] else 0,
                                     server_queued=tick if overloaded and at < stop else 0,
                                     level=mask.count(0), offloaded_layers=mask.count(0)))
        events[rank] = samples
    trace["samples"] = [dict(row, client_pending=0) for row in events[0] if row["event"] == "sample"]
    return preparation, trace, events, drain


def test_stable_and_verified_overload_allow_controls_without_renaming_throughput():
    point = classify(*fixture())
    assert point["control_eligible"] and point["throughput_status"] == "steady"
    assert point["steady_tokens_s"] == 512
    point = classify(*fixture(overloaded=True))
    assert point["control_eligible"] and point["throughput_status"] == "verified_overload"
    assert point["steady_tokens_s"] is None and point["observed_tokens_s"] > 0
    assert point["flow_balance"]["arrivals_minus_completions"] >= 2


def test_control_evidence_keeps_queue_overload_distinct_from_bad_native_cadence():
    prep, trace, events, drain = fixture(overloaded=True)
    trace["http_workers"] = 1024
    point = classify(prep, trace, events, drain)
    assert point["throughput_status"] == "verified_overload"
    assert point["arrival_cadence"]["received_minus_scheduled_by_bin"] == [0] * 6
    for index in (6, 7):
        trace["requests"][index]["received_ns"] = 11 * NS
    point = classify(prep, trace, events, drain)
    assert point["throughput_status"] == "invalid"
    assert "scheduler_receive_cadence_differs_from_plan" in point["reasons"]["measurement"]
    assert "overload_queue_growth" in point["reasons"]["flow"]


@pytest.mark.parametrize("mode", ["transition", "resident"])
def test_no_stable_mixed_mechanism_stays_diagnostic(mode):
    point = classify(*fixture(overloaded=True, **{mode: True}))
    assert point["throughput_status"] == "invalid"
    assert not point["control_eligible"] and not point["mechanism_verified"]


def test_overload_does_not_excuse_failed_drain_or_missing_rank_qualification():
    prep, trace, events, drain = fixture(overloaded=True)
    events[7].pop(0)
    drain["complete"] = False
    point = classify(prep, trace, events, drain)
    assert not point["control_eligible"] and not point["measurement_verified"]
    assert point["mechanism_verified"]
    assert not point["drain_verified"] and not point["qualification_verified"]


def test_rebuild_binds_sources_without_exporting_private_rows(tmp_path):
    prep, trace, events, drain = fixture(overloaded=True)
    prep.update(source_bank_sha256="a"*64, capsule_sha256="b"*64, wave_identity="c"*64,
                fixed_kv_budget_bytes=100, pin_arrival_staging=False,
                pinned_source_bank_bytes_per_rank=0, contiguous_arrival_copy=False)
    sources = [dict(source_rid=f"source-{i}") for i in range(16)]
    prep["source_bank_sha256"] = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
    arrivals = []
    for i, row in enumerate(trace["requests"]):
        live, source = f"private-do-not-export-{i}", f"source-{i % 16}"
        row.update(transport_rid=live, source_rid=source)
        arrivals.append(dict(transport_rid=live, source_rid=source, at_s=i))
        events[0].append(dict(event="received", rank=0, rid=live, time_ns=row["received_ns"]))
    events[0].sort(key=lambda row: row["time_ns"])
    plan = {key: prep[key] for key in ("capsule_sha256", "wave_identity", "source_bank_sha256")}
    plan.update(schema="minimax-arrival-manifest-v1", tp_size=8, target_rps=1, decode_tokens=512,
                sources=sources, arrivals=arrivals, phases=[
                    dict(name="warmup", start_s=0, end_s=6),
                    dict(name="measured", start_s=6, end_s=30),
                    dict(name="drain", start_s=30, end_s=50)])
    raw = json.dumps(plan).encode()
    (tmp_path / "point-plan").write_bytes(raw)
    prep["plan_paths"] = [dict(path="point-plan", sha256=sha256(raw).hexdigest())]
    for name, data in (("prep", prep), ("trace", trace), ("drain", drain)):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    for rank, rows in events.items():
        (tmp_path / f"arrival-rank-{rank}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path, tmp_path / "drain")
    assert output["eligible_rates"] == [1]
    assert output["cpu_main_copy_max_runs"] == 0
    assert output["arrival_http_workers"] == 256
    assert output["evidence_sha256"]["private_trace"] == sha256((tmp_path / "trace").read_bytes()).hexdigest()
    assert len(output["evidence_sha256"]["rank_events"]) == 8
    assert "private-do-not-export" not in json.dumps(output)
    prep["cpu_main_copy_max_runs"] = 64
    (tmp_path / "prep").write_text(json.dumps(prep), encoding="utf-8")
    assert rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path,
                   tmp_path / "drain")["cpu_main_copy_max_runs"] == 64
    prep["arrival_http_workers"] = 1024
    (tmp_path / "prep").write_text(json.dumps(prep), encoding="utf-8")
    with pytest.raises(ValueError, match="capacity differs"):
        rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path, tmp_path / "drain")
    trace["http_workers"] = 1024
    for row in trace["requests"]:
        row["dispatch_lag_ns"] = 0
    (tmp_path / "trace").write_text(json.dumps(trace), encoding="utf-8")
    assert rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path,
                   tmp_path / "drain")["arrival_http_workers"] == 1024
    trace["requests"][0]["dispatch_lag_ns"] = 1
    (tmp_path / "trace").write_text(json.dumps(trace), encoding="utf-8")
    with pytest.raises(ValueError, match="dispatch lag differs"):
        rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path, tmp_path / "drain")
    trace["requests"][0]["dispatch_lag_ns"] = 0
    trace["requests"][0]["received_ns"] += 1
    (tmp_path / "trace").write_text(json.dumps(trace), encoding="utf-8")
    with pytest.raises(ValueError, match="scheduler intake"):
        rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path, tmp_path / "drain")
    trace["requests"][0]["source_rid"] = "source-15"
    (tmp_path / "trace").write_text(json.dumps(trace), encoding="utf-8")
    with pytest.raises(ValueError, match="source or schedule"):
        rebuild(tmp_path / "prep", tmp_path / "trace", tmp_path, tmp_path / "drain")


@pytest.mark.parametrize("value", [True, None, 0, "false"])
def test_profiled_marker_requires_literal_false_when_present(value):
    prep, trace, events, drain = fixture()
    prep["profiled"] = value
    with pytest.raises(ValueError, match="profiled"):
        classify(prep, trace, events, drain)
