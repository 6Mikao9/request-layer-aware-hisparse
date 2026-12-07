"""Build and validate a fully drained automatic D history for clean controls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.minimax_arrival_control_evidence import (
    NS, SCHEMA as POINT_SCHEMA, _read, _verify_intake, _verify_plan, arrival_http_workers, classify,
    control_identity, rebuild,
)


SCHEMA = "minimax-arrival-matched-history-v1"
WARMUP_ONLY = "warmup_only"
REPLAY_STOP = "matched_d_warmup_only"


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _schedule(plan):
    # Host pool resources are intentionally arm-specific. The offered work and
    # timing are identical, including the point's position-specific transport IDs.
    return _digest({key: plan[key] for key in (
        "schema", "tp_size", "run_id", "target_rps", "decode_tokens", "phases", "sources",
        "arrivals", "wave_identity", "capsule_sha256", "source_bank_sha256",
    )})


def _check_clean(record):
    if record.get("profiled", False) is not False or "nsight_capture" in record:
        raise ValueError("profiled observations cannot authorize clean replay")


def _warmup_prefix(plan):
    boundary = next(phase["start_s"] for phase in plan["phases"] if phase["name"] == "measured")
    arrivals = plan["arrivals"]
    count = sum(row["at_s"] < boundary for row in arrivals)
    if not 0 < count < len(arrivals) or arrivals[count - 1]["at_s"] >= boundary:
        raise ValueError("expected a nonempty ordered warmup prefix and an unoffered measured suffix")
    if any(row["at_s"] < boundary for row in arrivals[count:]):
        raise ValueError("expected a contiguous warmup prefix")
    return dict(kind=WARMUP_ONLY, offered_requests=count, offered_prefix_sha256=_digest(arrivals[:count]))


def verify_warmup_replay(plan, trace, events, drain, arm):
    """Verify a skipped D workload or its control replay using native receipts."""
    prefix = _warmup_prefix(plan)
    rows = trace["requests"]
    count = prefix["offered_requests"]
    start = trace["offer"]["start_ns"]
    measured = next(phase for phase in plan["phases"] if phase["name"] == "measured")
    end = next(phase["end_s"] for phase in plan["phases"] if phase["name"] == "drain")
    boundary = start + round(measured["start_s"] * NS)
    full_end = start + round(measured["end_s"] * NS)
    stop = trace["effective_offer_end_ns"]
    deadline = trace["effective_drain_deadline_ns"]
    receipt = trace.get("precheck_receipt") or {}
    reason = "no_verified_sustained_offload" if arm == "D" else REPLAY_STOP
    if (trace.get("arm") != arm or trace.get("target_rps") != plan["target_rps"]
            or trace.get("schema") != "minimax-arrival-trace-v1" or trace.get("precheck_skipped") is not True
            or receipt.get("eligible") is not False or receipt.get("reason") != reason
            or trace.get("frozen_plan") != plan
            or trace.get("decode_tokens_per_request") != 512
            or trace.get("decode_only") is not True or trace.get("boundary_tokens_excluded") is not True
            or trace.get("server_receive_boundary") != "native_scheduler_received_on_same_host_monotonic_clock"
            or trace["offer"]["end_ns"] != full_end
            or trace["measured"] != dict(start_ns=boundary, end_ns=full_end)
            or not boundary <= stop < full_end
            or deadline != stop + round((end - measured["end_s"]) * NS)
            or len(rows) != len(plan["arrivals"]) or trace["planned_requests"] != len(rows)):
        raise ValueError("expected ordered D history with complete, non-skipped offers or a verified warmup stop")
    for arrival, row in zip(plan["arrivals"], rows, strict=True):
        if (row["transport_rid"] != arrival["transport_rid"] or row["source_rid"] != arrival["source_rid"]
                or row["scheduled_ns"] != start + round(arrival["at_s"] * NS)):
            raise ValueError("warmup replay workload differs from the frozen plan")
    _verify_intake(trace, events[0])
    for row in rows[:count]:
        sent, received, done = (row[key] for key in ("sent_ns", "received_ns", "completed_ns"))
        updates = row["events"]
        if (row["successful"] is not True or None in (sent, received, done)
                or not row["scheduled_ns"] <= sent < stop
                or not sent <= received <= done <= deadline or "failed_ns" in row
                or not updates or updates[-1][1] != 512 or not received <= updates[-1][0] <= done):
            raise ValueError("warmup replay requires every offered request to complete and drain")
    if any(row["successful"] is not False or row["events"] or "failed_ns" in row
           or any(row[key] is not None for key in ("sent_ns", "received_ns", "completed_ns"))
           for row in rows[count:]):
        raise ValueError("warmup replay offered a request from the measured suffix")
    last_done = max(row["completed_ns"] for row in rows[:count])
    if (trace["drained"] is not True
            or not all(drain[key] is True for key in ("complete", "client_complete", "server_empty"))
            or drain["expected_requests"] != count or drain["successful_requests"] != count
            or drain["last_completion_ns"] != last_done
            or not any(row["event"] == "sample" and row["rank"] == 0
                       and max(last_done, stop) <= row["time_ns"] <= deadline + 4 * NS
                       and row["active"] == row["server_queued"] == 0 for row in events[0])
            or not all(any(row["event"] == "qualified" and row["rank"] == rank
                           and row.get("sources") == 16 and row["time_ns"] < start
                           for row in events[rank]) for rank in range(8))):
        raise ValueError("warmup replay requires scheduler drain and eight-rank qualification")
    return prefix


def _report_grid(selected, prefix_rates):
    if (not isinstance(selected, list) or not selected
            or any(type(rate) not in (int, float) for rate in selected)
            or selected != [rate for rate in prefix_rates if rate in selected]
            or selected[-1] != prefix_rates[-1]):
        raise ValueError("report rates must be an ordered subset of the D prefix ending at the target")
    return selected


def _bind_reference(ref, row, identity):
    _check_clean(ref)
    point = ref["point"]
    hashes = ref["evidence_sha256"]
    normalized = ref | {"arrival_http_workers": arrival_http_workers(ref)}
    if (ref.get("schema") != POINT_SCHEMA or ref.get("source_series") != "D"
            or any(normalized.get(key) != value for key, value in identity.items())
            or "kind" in row or ref["eligible_rates"] != [row["rate"]]
            or point["target_rps"] != row["rate"]
            or not all(point.get(key) is True for key in ("control_eligible", "measurement_verified",
                       "mechanism_verified", "drain_verified", "qualification_verified"))
            or point.get("throughput_status") not in ("steady", "verified_overload")
            or hashes["point_plan"] != row["frozen_plan_sha256"]
            or hashes["private_trace"] != row["trace_sha256"]
            or hashes["drain_receipt"] != row["drain_sha256"]):
        raise ValueError("point reference differs from the eligible D history at its report rate")
    return hashes


def build(root, through_rate, *, report_rates=None):
    prep_path = root / "arrival-plan.json"
    prep, prep_sha = _read(prep_path)
    _check_clean(prep)
    if (root / "arrival-nsight-capture.json").exists():
        raise ValueError("profiled observations cannot authorize clean replay")
    rates = prep["rates"]
    if rates != sorted(set(rates)) or through_rate not in rates:
        raise ValueError("target rate must be in the original D rate grid")
    expected = rates[:rates.index(through_rate) + 1]
    selected = _report_grid(report_rates, expected) if report_rates is not None else [through_rate]
    events_dir = root / "arrival-events"
    events, rank_hashes = {}, []
    for rank in range(8):
        raw = (events_dir / f"arrival-rank-{rank}.jsonl").read_bytes()
        events[rank] = [json.loads(line) for line in raw.splitlines()]
        rank_hashes.append(sha256(raw).hexdigest())
    qualification_ref = prep["qualification"]
    qualification_path = Path(qualification_ref["path"])
    if not qualification_path.is_absolute():
        qualification_path = root / qualification_path
    qualification, qualification_sha = _read(qualification_path)
    if qualification_sha != qualification_ref["sha256"]:
        raise ValueError("original qualification plan hash mismatch")
    identity = control_identity(prep)
    if (qualification["tp_size"] != 8 or qualification["decode_tokens"] != 512
            or len(qualification["arrivals"]) != 16
            or any(qualification[key] != identity[key]
                   for key in ("wave_identity", "capsule_sha256", "source_bank_sha256"))):
        raise ValueError("qualification plan differs from the D source identity")

    prefix, point_references = [], []
    previous_end = 0
    for index, rate in enumerate(expected):
        point = root / f"point-{index:02d}"
        trace_path, drain_path = point / "private-trace.json", point / "drain-receipt.json"
        trace, trace_sha = _read(trace_path)
        drain, drain_sha = _read(drain_path)
        _check_clean(trace)
        if (trace["target_rps"] != rate
                or trace["offer"]["start_ns"] < previous_end):
            raise ValueError("expected ordered D history")
        if prefix and not any(
                row["event"] == "sample"
                and previous_end <= row["time_ns"] <= trace["offer"]["start_ns"]
                and row["active"] == row["server_queued"] == 0 for row in events[0]):
            raise ValueError("missing scheduler drain between D history points")
        frozen_sha, plan = _verify_plan(prep, trace, prep_path, include_plan=True)
        workload = {}
        if trace.get("precheck_skipped") is True:
            if rate == through_rate:
                raise ValueError("target D point cannot be a skipped warmup")
            workload = verify_warmup_replay(plan, trace, events, drain, "D")
        else:
            _verify_intake(trace, events[0])
            outcome = classify(prep, trace, events, drain)
            if (not outcome["drain_verified"] or not outcome["qualification_verified"]
                    or any(row["sent_ns"] >= trace["offer"]["end_ns"] for row in trace["requests"])):
                raise ValueError("history requires full completion, scheduler drain and eight-rank qualification")
        previous_end = max(trace["effective_offer_end_ns"], drain["last_completion_ns"])
        prefix.append(dict(index=index, rate=rate, schedule_sha256=_schedule(plan),
                           frozen_plan_sha256=frozen_sha, trace_sha256=trace_sha, drain_sha256=drain_sha,
                           **workload))
        if rate in selected:
            if workload:
                raise ValueError(f"report rate {rate} is a skipped D warmup")
            ref = rebuild(prep_path, trace_path, events_dir, drain_path)
            if ref["eligible_rates"] != [rate]:
                label = "target D point" if rate == through_rate else f"D report rate {rate}"
                raise ValueError(f"{label} does not authorize a control")
            hashes = _bind_reference(ref, prefix[-1], identity)
            if hashes["preparation"] != prep_sha or hashes["rank_events"] != rank_hashes:
                raise ValueError("D preparation or rank logs changed while building matched history")
            point_references.append(ref)
    evidence = dict(schema=SCHEMA, source_series="D", **identity, original_rates=rates,
                    prefix=prefix, qualification_schedule_sha256=_schedule(qualification),
                    target_reference=point_references[-1])
    if report_rates is not None:
        evidence.update(report_rates=selected, point_references=point_references)
    evidence = json.loads(json.dumps(evidence, allow_nan=False))
    return dict(evidence, history_sha256=_digest(evidence))


def validate(path, receipt, qualification, plans):
    history, _ = _read(path)
    _check_clean(history)
    hashed = {key: value for key, value in history.items() if key != "history_sha256"}
    identity = control_identity(receipt)
    normalized = history | {"arrival_http_workers": arrival_http_workers(history)}
    if (history.get("schema") != SCHEMA or history.get("source_series") != "D"
            or history.get("history_sha256") != _digest(hashed)
            or any(normalized.get(key) != value for key, value in identity.items())):
        raise ValueError("matched history identity or integrity differs")
    reference = history["target_reference"]
    _check_clean(reference)
    target = reference["point"]["target_rps"]
    original = history["original_rates"]
    if original != sorted(set(original)) or target not in original:
        raise ValueError("invalid original D rate grid")
    expected = original[:original.index(target) + 1]
    prefix = history["prefix"]
    if ([row["index"] for row in prefix] != list(range(len(expected)))
            or [row["rate"] for row in prefix] != expected
            or [plan["target_rps"] for plan in plans] != expected
            or receipt["rates"] != expected
            or "kind" in prefix[-1]
            or reference["eligible_rates"] != [target]
            or reference["evidence_sha256"]["point_plan"] != prefix[-1]["frozen_plan_sha256"]
            or reference["evidence_sha256"]["private_trace"] != prefix[-1]["trace_sha256"]
            or reference["evidence_sha256"]["drain_receipt"] != prefix[-1]["drain_sha256"]):
        raise ValueError("controls must replay the complete ordered D rate prefix")
    if (_schedule(qualification) != history["qualification_schedule_sha256"]
            or any(_schedule(plan) != row["schedule_sha256"] for plan, row in zip(plans, prefix, strict=True))):
        raise ValueError("control source order or open-loop schedule differs from D history")
    for plan, row in zip(plans, prefix, strict=True):
        fields = {key: row[key] for key in ("kind", "offered_requests", "offered_prefix_sha256") if key in row}
        if fields and fields != _warmup_prefix(plan):
            raise ValueError("control warmup prefix differs from D history")
    if "report_rates" in history or "point_references" in history:
        selected = _report_grid(history.get("report_rates"), expected)
        refs = history.get("point_references")
        if not isinstance(refs, list) or len(refs) != len(selected) or refs[-1] != reference:
            raise ValueError("point references must match the predeclared report rates and terminal target")
        target_hashes = reference["evidence_sha256"]
        for rate, ref in zip(selected, refs, strict=True):
            hashes = _bind_reference(ref, prefix[expected.index(rate)], identity)
            if any(hashes[key] != target_hashes[key] for key in ("preparation", "rank_events")):
                raise ValueError("report point differs from the target D preparation or rank logs")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d_output", type=Path)
    parser.add_argument("--through-rate", type=float, required=True)
    parser.add_argument("--report-rates", type=float, nargs="+",
                        help="predeclare the eligible D rates that controls report, including the target")
    args = parser.parse_args()
    print(json.dumps(build(args.d_output, args.through_rate, report_rates=args.report_rates),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
