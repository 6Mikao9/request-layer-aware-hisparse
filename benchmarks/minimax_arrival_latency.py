"""Aggregate client-observed latency without exporting private trace rows."""

import argparse
import json
from pathlib import Path
from statistics import quantiles

from benchmarks.minimax_arrival_steady import NS, SCHEMA, summarize


def distribution(values, population, *, unit="ms"):
    if len(values) > population:
        raise ValueError("metric exceeds its cohort")
    ordered = sorted(values)
    result = dict(unit=unit, population=population, observed=len(ordered),
                  unobserved=population - len(ordered))
    for name, percentile in (("p50", 50), ("p95", 95), ("p99", 99)):
        result[name] = (None if not ordered else ordered[0] if len(ordered) == 1
                        else quantiles(ordered, n=100, method="inclusive")[percentile - 1])
    return result


def _ms(duration_ns):
    return duration_ns * (1000 / NS)


def _request_metrics(rows, start, stop):
    values = {key: [] for key in ("schedule_to_dispatch", "dispatch_to_scheduler_receive",
                                  "scheduler_receive_to_first_decode_delivery",
                                  "schedule_to_sse_completion", "client_decode_tpot_D32_D288")}
    unavailable_tpot = dict(endpoint_missing=0, endpoint_coalesced=0, endpoint_outside_window=0)
    for row in rows:
        scheduled, sent, received, done = (row[key] for key in (
            "scheduled_ns", "sent_ns", "received_ns", "completed_ns"))
        events = row["events"]
        if sent is not None:
            values["schedule_to_dispatch"].append(_ms(sent - scheduled))
        if sent is not None and received is not None:
            values["dispatch_to_scheduler_receive"].append(_ms(received - sent))
        first = next((at for at, count in events if count > 0), None)
        if received is not None and first is not None:
            if first < received:
                raise ValueError("first D delivery precedes scheduler reception")
            values["scheduler_receive_to_first_decode_delivery"].append(_ms(first - received))
        if done is not None:
            values["schedule_to_sse_completion"].append(_ms(done - scheduled))

        endpoints = {}
        previous = 0
        for at, n in events:
            for target in (32, 288):
                if previous < target <= n:
                    endpoints[target] = (at, n - previous == 1)
            previous = n
        if len(endpoints) != 2:
            unavailable_tpot["endpoint_missing"] += 1
        elif not all(single for _, single in endpoints.values()):
            unavailable_tpot["endpoint_coalesced"] += 1
        elif not all(start <= at < stop for at, _ in endpoints.values()):
            unavailable_tpot["endpoint_outside_window"] += 1
        else:
            values["client_decode_tpot_D32_D288"].append(_ms(endpoints[288][0] - endpoints[32][0]) / 256)
    result = {k: distribution(v, len(rows), unit="ms/token" if k.endswith("D32_D288") else "ms")
              for k, v in values.items()}
    result["client_decode_tpot_D32_D288"]["unavailable_reasons"] = unavailable_tpot
    return result


def aggregate(trace):
    measured, offer = trace["measured"], trace["offer"]
    start, stop = measured["start_ns"], measured["end_ns"]
    deadline = trace["effective_drain_deadline_ns"]
    if (trace["schema"] != SCHEMA or trace["decode_tokens_per_request"] != 512
            or type(deadline) is not int or deadline < stop or trace.get("precheck_skipped")):
        raise ValueError("expected a measured fixed-512 arrival trace")
    # Reuse the chronology/count checks from the throughput path. Stability
    # findings do not remove valid latency observations or censored arrivals.
    summarize(trace, warmup_ns=start - offer["start_ns"], window_ns=stop - start)
    rows = [row for row in trace["requests"] if start <= row["scheduled_ns"] < stop]
    completed, outcomes = [], dict(completed=0, failed=0, unsent=0, right_censored=0)
    censor_followup = []
    for row in rows:
        sent, done, failed = row["sent_ns"], row["completed_ns"], row.get("failed_ns")
        if (any(at > deadline for at in (sent, done, failed) if at is not None)
                or any(at > deadline for at, _ in row["events"])):
            raise ValueError("request evidence extends beyond the declared follow-up")
        if sent is None:
            outcomes["unsent"] += 1
        elif failed is not None:
            outcomes["failed"] += 1
        elif done is None:
            outcomes["right_censored"] += 1
            censor_followup.append(_ms(deadline - row["scheduled_ns"]))
        else:
            outcomes["completed"] += 1
            completed.append(row)
    return dict(
        schema="minimax-arrival-latency-v1", arm=trace["arm"], target_rps=trace["target_rps"],
        measured_seconds=(stop - start) / NS, followup_after_window_seconds=(deadline - stop) / NS,
        outcomes=outcomes, measured_arrivals=len(rows),
        cohort_metrics=_request_metrics(rows, start, stop),
        completed_subset_metrics=_request_metrics(completed, start, stop),
        censor_followup=distribution(censor_followup, outcomes["right_censored"]),
        timing_basis="client SSE delivery and native scheduler receive clock",
        percentiles_basis="observed values only; no censor adjustment or token interpolation",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    points = [aggregate(json.loads(path.read_bytes())) for path in args.traces]
    print(json.dumps({"points": points}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
