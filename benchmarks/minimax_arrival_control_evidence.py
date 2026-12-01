"""Offline v2 control evidence for a measured automatic MiniMax D point."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from benchmarks.minimax_arrival_client import LEGACY_HTTP_WORKERS, validate_http_workers
from benchmarks.minimax_arrival_pressure import NS, summarize_pressure
from benchmarks.minimax_arrival_steady import summarize


SCHEMA = "minimax-arrival-pressure-evidence-v2"
CONTROL_KEYS = (
    "source_bank_sha256", "capsule_sha256", "wave_identity", "fixed_kv_budget_bytes",
    "graph_buckets", "warmup_s", "measured_s", "drain_s", "pin_arrival_staging",
    "pinned_source_bank_bytes_per_rank", "contiguous_arrival_copy", "cpu_main_copy_max_runs", "async_cpu_main",
    "arrival_http_workers",
)
FLOW_REASONS = {"overload_queue_growth", "active_work_growth",
                "completion_rate_differs_from_arrivals", "unstable_token_rate"}


def cpu_main_copy_run_limit(record):
    limit = record.get("cpu_main_copy_max_runs", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("CPU main-copy run limit must be a nonnegative integer")
    return limit


def control_identity(preparation):
    normalized = preparation | {"cpu_main_copy_max_runs": cpu_main_copy_run_limit(preparation),
                                "async_cpu_main": async_cpu_main_enabled(preparation),
                                "arrival_http_workers": arrival_http_workers(preparation)}
    return {key: normalized[key] for key in CONTROL_KEYS}


def async_cpu_main_enabled(record):
    value = record.get("async_cpu_main", False)
    if type(value) is not bool:
        raise ValueError("async CPU main copy switch must be boolean")
    return value


def arrival_http_workers(record):
    return validate_http_workers(record.get("arrival_http_workers", LEGACY_HTTP_WORKERS))


def classify(preparation, trace, events, drain):
    if preparation.get("profiled", False) is not False:
        raise ValueError("profiled observations cannot authorize clean controls")
    if (preparation["schema"] != "minimax-arrival-preparation-v1"
            or preparation["series"] != "D" or trace["arm"] != "D"
            or trace["target_rps"] not in preparation["rates"]
            or trace.get("decode_tokens_per_request") != 512
            or trace.get("precheck_skipped") is not False):
        raise ValueError("expected an offered automatic D point and its preparation")
    planned = trace["planned_requests"]
    window_start, window_end = (trace["measured"][key] for key in ("start_ns", "end_ns"))
    warm, width, followup = (preparation[key] for key in ("warmup_s", "measured_s", "drain_s"))
    offer = trace["offer"]
    deadline = trace["effective_drain_deadline_ns"]
    if (set(events) != set(range(8))
            or any(type(v) is not int or v <= 0 for v in (warm, width, followup, planned))
            or (window_start, window_end, deadline) != (
                offer["start_ns"] + warm * NS, offer["end_ns"], offer["end_ns"] + followup * NS)
            or window_end - window_start != width * NS
            or trace["effective_offer_end_ns"] != offer["end_ns"]):
        raise ValueError("measurement boundaries or eight-rank evidence differ from the plan")

    point = summarize(trace, warmup_ns=warm * NS, window_ns=width * NS)
    pressure = summarize_pressure(events, start_ns=window_start, stop_ns=window_end,
                                  throughput_point=point, graph_buckets=preparation["graph_buckets"])
    mechanism_reasons = [reason for reason in pressure["reasons"] if reason != "throughput_window_unstable"]
    mechanism = not mechanism_reasons

    rows = trace["requests"]
    all_complete = (len(rows) == planned
                    and all(row["successful"] and row["sent_ns"] is not None
                            and row["received_ns"] is not None and row["completed_ns"] <= deadline
                            for row in rows))
    last_done = max((row["completed_ns"] for row in rows if row["successful"]), default=0)
    empty = any(row["event"] == "sample" and max(last_done, window_end) <= row["time_ns"] <= deadline + 4 * NS
                and row["active"] == row["server_queued"] == 0 for row in events[0])
    drain_verified = (all_complete and trace["drained"] is True and empty
                      and all(drain[key] is True for key in ("complete", "client_complete", "server_empty"))
                      and drain["expected_requests"] == drain["successful_requests"] == planned
                      and drain["last_completion_ns"] == last_done)
    qualification_verified = all(any(row["event"] == "qualified" and row.get("sources") == 16
                                     and row["time_ns"] < offer["start_ns"] for row in events[rank])
                                 for rank in range(8))
    measurement_reasons = [reason for reason in point["reasons"] if reason not in FLOW_REASONS]
    if not drain_verified:
        measurement_reasons.append("full_offer_success_and_drain_not_verified")
    if not qualification_verified:
        measurement_reasons.append("eight_rank_source_qualification_not_verified")
    if point["server_received_rps"] is None:
        measurement_reasons.append("actual_server_received_rate_not_verified")
    measurement = not measurement_reasons

    flow_delta = point["flow_balance"]["arrivals_minus_completions"]
    overload = pressure["queue_growth_overload"] and flow_delta >= 2
    if not (measurement and mechanism):
        status = "invalid"
    elif point["stable"]:
        status = "steady"
    elif overload:
        status = "verified_overload"
    else:
        status = "invalid"
    return dict(
        target_rps=point["target_rps"], control_eligible=status != "invalid",
        throughput_status=status, measurement_verified=measurement, mechanism_verified=mechanism,
        reasons=dict(mechanism=mechanism_reasons, measurement=measurement_reasons, flow=point["reasons"]),
        steady_tokens_s=point["steady_tokens_s"] if status == "steady" else None,
        observed_tokens_s=point["observed_tokens_s"], server_received_rps=point["server_received_rps"],
        completion_rps=point["completion_rps"], measured_ns=width * NS,
        flow_balance=point["flow_balance"], bin_counts=point["bin_counts"], outcome_counts=point["offer_outcomes"],
        drain_verified=drain_verified, qualification_verified=qualification_verified,
        pressure=pressure,
        **({"arrival_cadence": point["arrival_cadence"]} if "arrival_cadence" in point else {}),
    )


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _verify_plan(prep, trace, preparation_path, *, include_plan=False):
    rates, refs = prep["rates"], prep["plan_paths"]
    if len(rates) != len(refs) or len(set(rates)) != len(rates):
        raise ValueError("preparation must bind exactly one plan per rate")
    ref = refs[rates.index(trace["target_rps"])]
    path = Path(ref["path"])
    if not path.is_absolute():
        path = preparation_path.parent / path
    plan, digest = _read(path)
    if digest != ref["sha256"]:
        raise ValueError("frozen point plan SHA256 mismatch")
    if (plan["schema"] != "minimax-arrival-manifest-v1" or plan["tp_size"] != 8
            or plan["decode_tokens"] != 512 or plan["target_rps"] != trace["target_rps"]
            or any(plan[key] != prep[key] for key in ("capsule_sha256", "wave_identity", "source_bank_sha256"))):
        raise ValueError("point plan does not match preparation or trace")
    sources = plan["sources"]
    source_sha = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
    source_rids = {source["source_rid"] for source in sources}
    if source_sha != prep["source_bank_sha256"] or len(sources) != len(source_rids) or len(sources) != 16:
        raise ValueError("point plan does not bind a valid 16-source bank")
    arrivals, requests = plan["arrivals"], trace["requests"]
    if len(arrivals) != trace["planned_requests"] or len(requests) != len(arrivals):
        raise ValueError("trace request count differs from frozen plan")
    has_capacity = "arrival_http_workers" in prep or "http_workers" in trace
    if has_capacity:
        capacity = validate_http_workers(arrival_http_workers(prep), planned_requests=len(arrivals))
        if ("arrival_http_workers" not in prep or type(trace.get("http_workers")) is not int
                or trace["http_workers"] != capacity):
            raise ValueError("trace HTTP worker capacity differs from preparation")
    live = set()
    origin = trace["offer"]["start_ns"]
    warm, measured, drain = (prep[key] for key in ("warmup_s", "measured_s", "drain_s"))
    if plan["phases"] != [
        dict(name="warmup", start_s=0, end_s=warm),
        dict(name="measured", start_s=warm, end_s=warm + measured),
        dict(name="drain", start_s=warm + measured, end_s=warm + measured + drain),
    ]:
        raise ValueError("frozen point phases differ from preparation")
    for arrival, request in zip(arrivals, requests, strict=True):
        rid, source = arrival["transport_rid"], arrival["source_rid"]
        if (rid in live or rid in source_rids or source not in source_rids
                or rid != request.get("transport_rid") or source != request.get("source_rid")
                or request["scheduled_ns"] != origin + round(arrival["at_s"] * NS)):
            raise ValueError("trace transport, source or schedule differs from frozen plan")
        if has_capacity:
            sent, lag = request["sent_ns"], request.get("dispatch_lag_ns")
            if ("dispatch_lag_ns" not in request
                    or (sent is None and lag is not None)
                    or (sent is not None and (type(lag) is not int or lag < 0
                                              or lag != sent - request["scheduled_ns"]))):
                raise ValueError("trace HTTP dispatch lag differs from scheduled and sent timestamps")
        live.add(rid)
    return (digest, plan) if include_plan else digest


def _verify_intake(trace, rank_zero):
    expected = {row["transport_rid"]: row["received_ns"] for row in trace["requests"]}
    observed = {}
    for row in rank_zero:
        if row["event"] == "received" and row["rid"] in expected:
            if row["rid"] in observed:
                raise ValueError("rank-zero intake contains duplicate planned requests")
            observed[row["rid"]] = row["time_ns"]
    if observed != {rid: stamp for rid, stamp in expected.items() if stamp is not None}:
        raise ValueError("trace scheduler intake does not match this event log")


def rebuild(preparation_path, trace_path, events_dir, drain_path):
    prep, prep_sha = _read(preparation_path)
    if prep.get("profiled", False) is not False:
        raise ValueError("profiled observations cannot authorize clean controls")
    trace, trace_sha = _read(trace_path)
    plan_sha = _verify_plan(prep, trace, preparation_path)
    drain, drain_sha = _read(drain_path)
    logs, hashes = {}, []
    for rank in range(8):
        raw = (events_dir / f"arrival-rank-{rank}.jsonl").read_bytes()
        logs[rank] = [json.loads(line) for line in raw.splitlines()]
        hashes.append(sha256(raw).hexdigest())
    _verify_intake(trace, logs[0])
    point = classify(prep, trace, logs, drain)
    identity = control_identity(prep)
    for key in ("source_bank_sha256", "capsule_sha256", "wave_identity"):
        if type(identity[key]) is not str or not re.fullmatch("[0-9a-f]{64}", identity[key]):
            raise ValueError("invalid preparation identity digest")
    return dict(schema=SCHEMA, source_series="D", **identity, point=point,
                eligible_rates=[point["target_rps"]] if point["control_eligible"] else [],
                evidence_sha256=dict(preparation=prep_sha, point_plan=plan_sha, private_trace=trace_sha,
                                     drain_receipt=drain_sha, rank_events=hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("drain", type=Path)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.preparation, args.trace, args.events, args.drain),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
