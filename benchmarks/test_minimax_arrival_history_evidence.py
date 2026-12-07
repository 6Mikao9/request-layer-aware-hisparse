from copy import deepcopy
from hashlib import sha256
import json

import pytest

from benchmarks import minimax_arrival_history_evidence as history
from benchmarks.test_minimax_arrival_control_evidence import NS, fixture


def save(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return dict(path=path.name, sha256=sha256(raw).hexdigest())


def record(root, *, rates=(1, 2)):
    prep, _, _, _ = fixture()
    sources = [dict(source_rid=f"source-{i}") for i in range(16)]
    prep.update(rates=list(rates), fixed_kv_budget_bytes=5, pin_arrival_staging=True,
                pinned_source_bank_bytes_per_rank=32, contiguous_arrival_copy=True,
                cpu_main_copy_max_runs=64, source_bank_sha256=sha256(
                    json.dumps(sources, separators=(",", ":")).encode()).hexdigest(),
                wave_identity="a"*64, capsule_sha256="b"*64)
    common = {key: prep[key] for key in ("wave_identity", "capsule_sha256", "source_bank_sha256")}
    common.update(schema="minimax-arrival-manifest-v1", tp_size=8, decode_tokens=512, sources=sources)
    qualification = dict(common, run_id="qualification", target_rps=20, phases=[],
                         arrivals=[dict(source_rid=f"source-{i}") for i in range(16)])
    prep["qualification"] = save(root / "qualification.json", qualification)
    prep["plan_paths"] = []
    logs = [[] for _ in range(8)]
    plans = []
    for i, rate in enumerate(prep["rates"]):
        _, trace, events, drain = fixture(transition=i == 0)
        offset = i * 60 * NS
        for phase in ("offer", "measured"):
            trace[phase] = {key: value + offset for key, value in trace[phase].items()}
        for key in ("effective_offer_end_ns", "effective_drain_deadline_ns"):
            trace[key] += offset
        trace.update(target_rps=rate, requests=[], planned_requests=30 * rate)
        arrivals = []
        for index in range(30 * rate):
            source, rid = sources[index % 16]["source_rid"], f"private-{i}-{index}"
            stamp = trace["offer"]["start_ns"] + round((index / rate) * NS)
            done = stamp + NS // 2
            trace["requests"].append(dict(scheduled_ns=stamp, sent_ns=stamp, received_ns=stamp,
                                          completed_ns=done, successful=True, events=[[done, 512]],
                                          transport_rid=rid, source_rid=source))
            arrivals.append(dict(transport_rid=rid, source_rid=source, at_s=index / rate))
            logs[0].append(dict(rank=0, event="received", time_ns=stamp, rid=rid))
        drain.update(expected_requests=30 * rate, successful_requests=30 * rate,
                     last_completion_ns=trace["requests"][-1]["completed_ns"])
        for rank in range(8):
            for event in events[rank]:
                event["time_ns"] += offset
                logs[rank].append(event)
        trace["samples"] = [dict(event, client_pending=0) for event in events[0] if event["event"] == "sample"]
        plan = dict(common, run_id=f"rate-{i:02d}", target_rps=rate, arrivals=arrivals,
                    phases=[dict(name="warmup", start_s=0, end_s=6),
                            dict(name="measured", start_s=6, end_s=30),
                            dict(name="drain", start_s=30, end_s=50)])
        prep["plan_paths"].append(save(root / f"plan-{i}.json", plan))
        plans.append(plan)
        point = root / f"point-{i:02d}"
        point.mkdir()
        save(point / "private-trace.json", trace)
        save(point / "drain-receipt.json", drain)
    save(root / "arrival-plan.json", prep)
    event_dir = root / "arrival-events"
    event_dir.mkdir()
    for rank, rows in enumerate(logs):
        (event_dir / f"arrival-rank-{rank}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in sorted(rows, key=lambda row: row["time_ns"])),
            encoding="utf-8")
    return prep, qualification, plans


def test_matched_history_binds_complete_schedule_and_detects_tampering(tmp_path):
    prep, qualification, plans = record(tmp_path)
    with pytest.raises(ValueError, match="target D point"):
        history.build(tmp_path, 1)
    result = history.build(tmp_path, 2)
    assert result["target_reference"]["eligible_rates"] == [2]
    assert [entry["rate"] for entry in result["prefix"]] == [1, 2]
    assert "private-" not in json.dumps(result)
    path = tmp_path / "history.json"
    save(path, result)
    assert history.validate(path, prep, qualification, plans) == result
    with pytest.raises(ValueError, match="complete ordered"):
        history.validate(path, dict(prep, rates=[2]), qualification, plans[1:])
    with pytest.raises(ValueError, match="complete ordered"):
        history.validate(path, prep, qualification, plans[::-1])
    with pytest.raises(ValueError, match="integrity"):
        history.validate(path, dict(prep, cpu_main_copy_max_runs=0), qualification, plans)
    changed = deepcopy(plans)
    changed[0]["arrivals"][0]["source_rid"] = "different"
    with pytest.raises(ValueError, match="source order"):
        history.validate(path, prep, qualification, changed)
    result["prefix"][0]["trace_sha256"] = "tampered"
    save(path, result)
    with pytest.raises(ValueError, match="integrity"):
        history.validate(path, prep, qualification, plans)


@pytest.mark.parametrize("failure", ["profile", "missing", "skipped", "undrained"])
def test_builder_rejects_incomplete_or_profiled_prefix(tmp_path, failure):
    prep, _, _ = record(tmp_path)
    point = tmp_path / "point-00"
    trace_path = point / "private-trace.json"
    drain_path = point / "drain-receipt.json"
    if failure == "profile":
        save(tmp_path / "arrival-plan.json", dict(prep, profiled=True))
    elif failure == "missing":
        drain_path.unlink()
        with pytest.raises(FileNotFoundError):
            history.build(tmp_path, 2)
        return
    elif failure == "skipped":
        save(trace_path, dict(json.loads(trace_path.read_text()), precheck_skipped=True))
    else:
        save(drain_path, dict(json.loads(drain_path.read_text()), complete=False))
    with pytest.raises(ValueError, match="profiled|non-skipped|drain"):
        history.build(tmp_path, 2)


def skip_warmup(root, plan):
    point = root / "point-00"
    trace = json.loads((point / "private-trace.json").read_text())
    stop = trace["measured"]["start_ns"]
    trace.update(precheck_skipped=True, frozen_plan=plan,
                 precheck_receipt=dict(eligible=False, reason="no_verified_sustained_offload"),
                 effective_offer_end_ns=stop, effective_drain_deadline_ns=stop + 20 * NS,
                 server_receive_boundary="native_scheduler_received_on_same_host_monotonic_clock")
    offered = [row for row in trace["requests"] if row["scheduled_ns"] < stop]
    suffix = {row["transport_rid"] for row in trace["requests"] if row["scheduled_ns"] >= stop}
    for row in trace["requests"][len(offered):]:
        row.update(sent_ns=None, received_ns=None, completed_ns=None, successful=False, events=[])
    save(point / "private-trace.json", trace)
    drain = dict(complete=True, client_complete=True, server_empty=True, expected_requests=len(offered),
                 successful_requests=len(offered), last_completion_ns=offered[-1]["completed_ns"])
    save(point / "drain-receipt.json", drain)
    event_file = root / "arrival-events" / "arrival-rank-0.jsonl"
    events = [json.loads(line) for line in event_file.read_text().splitlines()]
    events = [row for row in events if row.get("rid") not in suffix]
    for row in events:
        if row["event"] == "sample" and drain["last_completion_ns"] <= row["time_ns"] < trace["offer"]["end_ns"]:
            row.update(active=0, server_queued=0)
    event_file.write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
    return trace, drain


def test_matched_history_warmup_stop_binds_offered_subset_and_full_plan(tmp_path):
    prep, qualification, plans = record(tmp_path)
    skip_warmup(tmp_path, plans[0])
    result = history.build(tmp_path, 2)
    entry = result["prefix"][0]
    assert entry["kind"] == history.WARMUP_ONLY
    assert entry["offered_requests"] == 6
    assert entry["offered_prefix_sha256"] == history._digest(plans[0]["arrivals"][:6])
    assert "private-" not in json.dumps(result)
    assert result["target_reference"]["eligible_rates"] == [2]
    path = tmp_path / "history.json"
    save(path, result)
    assert history.validate(path, prep, qualification, plans) == result
    with pytest.raises(ValueError, match="target D point"):
        history.build(tmp_path, 1)
    entry["offered_requests"] = 5
    result["history_sha256"] = history._digest({k: v for k, v in result.items() if k != "history_sha256"})
    save(path, result)
    with pytest.raises(ValueError, match="warmup prefix"):
        history.validate(path, prep, qualification, plans)


def test_matched_history_predeclares_multiple_verified_reports(tmp_path):
    prep, qualification, plans = record(tmp_path, rates=(1, 2, 3))
    with pytest.raises(ValueError, match="D report rate 1 does not authorize"):
        history.build(tmp_path, 3, report_rates=[1, 3])
    skip_warmup(tmp_path, plans[0])
    with pytest.raises(ValueError, match="skipped D warmup"):
        history.build(tmp_path, 3, report_rates=[1, 2, 3])
    with pytest.raises(ValueError, match="ordered subset"):
        history.build(tmp_path, 3, report_rates=[3, 2])
    with pytest.raises(ValueError, match="ending at the target"):
        history.build(tmp_path, 3, report_rates=[2])

    result = history.build(tmp_path, 3, report_rates=[2, 3])
    assert result["report_rates"] == [2, 3]
    first, target = result["point_references"]
    assert first["eligible_rates"] == [2]
    assert target["eligible_rates"] == [3]
    assert target == result["target_reference"]
    assert first["evidence_sha256"]["point_plan"] == result["prefix"][1]["frozen_plan_sha256"]
    assert first["evidence_sha256"]["rank_events"] == target["evidence_sha256"]["rank_events"]
    assert "private-" not in json.dumps(result)
    path = tmp_path / "history.json"
    save(path, result)
    assert history.validate(path, prep, qualification, plans) == result

    for key in ("private_trace", "rank_events"):
        tampered = deepcopy(result)
        tampered["point_references"][0]["evidence_sha256"][key] = "unrelated evidence"
        tampered["history_sha256"] = history._digest({k: v for k, v in tampered.items() if k != "history_sha256"})
        save(path, tampered)
        with pytest.raises(ValueError, match="point reference|rank logs"):
            history.validate(path, prep, qualification, plans)


@pytest.mark.parametrize("failure", ["dropped", "measured", "native", "drain", "qualification"])
def test_warmup_only_history_requires_complete_native_prefix(tmp_path, failure):
    _, _, plans = record(tmp_path)
    trace, drain = skip_warmup(tmp_path, plans[0])
    point = tmp_path / "point-00"
    if failure == "qualification":
        log = tmp_path / "arrival-events" / "arrival-rank-7.jsonl"
        lines = [line for line in log.read_text().splitlines() if json.loads(line)["event"] != "qualified"]
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif failure == "drain":
        save(point / "drain-receipt.json", dict(drain, server_empty=False))
    elif failure == "dropped":
        trace["requests"][5]["sent_ns"] = None
    elif failure == "measured":
        trace["requests"][6]["sent_ns"] = trace["measured"]["start_ns"]
    else:
        trace["requests"][0]["received_ns"] += 1
    save(point / "private-trace.json", trace)
    with pytest.raises(ValueError, match="warmup replay|intake"):
        history.build(tmp_path, 2)
