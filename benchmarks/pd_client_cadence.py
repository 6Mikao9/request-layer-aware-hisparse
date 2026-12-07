"""Client-observed steady D cadence shared by SGLang and vLLM."""

import itertools


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lo = int(x)
    return ordered[lo] + (x - lo) * (
        ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo]
    )


def summarize(events_by_rid, warm, steps):
    """Measure D progress using SSE update arrival times on a common client clock.

    The throughput from nominal cohort progress uses batch * steps. The
    received-token rate counts whole updates in (latest start, latest end],
    including tokens beyond the nominal end ordinal of faster requests.
    """
    if not events_by_rid or warm < 1 or steps < 1:
        raise ValueError("empty client measurement")
    arrivals = []
    intervals = []
    event_ends = []
    received_updates = []
    request_tpots = []
    coalesced = hidden = 0
    for events in events_by_rid.values():
        seen = {}
        ends = {}
        count = 0
        previous = None
        for total, ns in events:
            if (
                type(total) is not int
                or total <= count
                or (previous is not None and ns < previous)
            ):
                raise ValueError("nonmonotonic client token stream")
            received_updates.append((ns, total - count))
            if warm <= total <= warm + steps:
                ends[total] = ns
            if total >= warm and count < warm + steps:
                if total - count > 1:
                    coalesced += 1
                    hidden += max(0, min(total, warm + steps) - max(count + 1, warm))
                else:
                    seen[total] = ns
            count, previous = total, ns
        if count < warm + steps:
            raise ValueError("incomplete client measurement")
        intervals.extend(
            (seen[i] - seen[i - 1]) / 1e6
            for i in range(warm + 1, warm + steps + 1)
            if i in seen and i - 1 in seen
        )
        arrivals.append(seen)
        event_ends.append(ends)
        if warm in ends and warm + steps in ends:
            request_tpots.append((ends[warm + steps] - ends[warm]) / steps / 1e6)
    complete = all(all(i in r for i in range(warm, warm + steps + 1)) for r in arrivals)
    frontier = (
        [max(r[i] for r in arrivals) for i in range(warm, warm + steps + 1)]
        if complete
        else []
    )
    diffs = [(b - a) / 1e6 for a, b in itertools.pairwise(frontier)]
    endpoints = all(warm in e and warm + steps in e for e in event_ends)
    seconds = actual_received = None
    if endpoints:
        start = max(e[warm] for e in event_ends)
        end = max(e[warm + steps] for e in event_ends)
        seconds = (end - start) / 1e9
        actual_received = sum(delta for ns, delta in received_updates if start < ns <= end)
    nominal_progress = len(arrivals) * steps
    return {
        "whole_window_seconds": seconds,
        "whole_window_metric_kind": "nominal_cohort_progress",
        "nominal_progress_tokens": nominal_progress,
        "whole_window_tokens_s": nominal_progress / seconds
        if seconds and seconds > 0
        else None,
        "actual_window_received_tokens": actual_received,
        "actual_window_received_tokens_s": actual_received / seconds
        if seconds and seconds > 0
        else None,
        "per_request_tpot_sample_count": len(request_tpots),
        "per_request_tpot_p50_ms": percentile(request_tpots, 0.5),
        "per_request_tpot_p95_ms": percentile(request_tpots, 0.95),
        "frontier_ns": frontier,
        "batch": len(arrivals),
        "warm": warm,
        "steps": steps,
        "measured_coalesced_updates": coalesced,
        "coalesced_interior_boundaries": hidden,
        "observed_request_intervals": len(intervals),
        "expected_request_intervals": len(arrivals) * steps,
        "request_itl_p50_ms": percentile(intervals, 0.5),
        "request_itl_p95_ms": percentile(intervals, 0.95),
        "wave_frontiers_complete": complete,
        "wave_tpot_p50_ms": percentile(diffs, 0.5),
        "wave_tpot_p95_ms": percentile(diffs, 0.95),
    }


def summarize_fixed_window(events_by_rid, *, batch, warm, steps):
    """Require complete, resolved client arrivals for a fixed decode window.

    Each request supplies (cumulative fresh D ordinal, client nanoseconds)
    pairs on a shared monotonic clock. D<warm> is the anchor, so D32..D128
    contains 96 timed intervals. The client frontier is the latest arrival
    at each ordinal. Scheduler batch size and graph replay need separate proof.
    """
    if type(batch) is not int or batch < 1 or len(events_by_rid) != batch:
        raise ValueError("client trace must cover the declared batch")
    if type(warm) is not int or warm < 1 or type(steps) is not int or steps < 1:
        raise ValueError("invalid fixed decode window")
    for events in events_by_rid.values():
        previous_ns = None
        for ordinal, ns in events:
            if type(ns) is not int or ns < 0:
                raise ValueError("expected nonnegative integer client nanoseconds")
            if type(ordinal) is not int:
                raise ValueError("expected integer client token ordinals")
            if warm < ordinal <= warm + steps and ns == previous_ns:
                raise ValueError("unresolved client arrivals at the same timestamp")
            previous_ns = ns
    result = summarize(events_by_rid, warm, steps)
    if not result["wave_frontiers_complete"]:
        raise ValueError("fixed window requires individually timed arrivals at every ordinal")
    return result


def paired_clean_windows(sglang_events, vllm_events, *, batch, warm, steps):
    """Compare one common window without exposing request keys or timestamps.

    Both inputs use cumulative fresh D outputs, with P's boundary excluded.
    The caller selects two clean artifacts from the same offered cohort.
    """
    if type(batch) is not int or batch < 1 or any(
            len(events) != batch for events in (sglang_events, vllm_events)):
        raise ValueError("both clean traces must cover the declared batch")
    rows = {}
    for name, events in (("sglang", sglang_events), ("vllm", vllm_events)):
        row = summarize(events, warm, steps)
        row.pop("frontier_ns")
        seconds = row["whole_window_seconds"]
        row["whole_window_wave_tpot_ms"] = seconds * 1000 / steps if seconds and seconds > 0 else None
        rows[name] = row
    return dict(batch=batch, warm=warm, steps=steps, **rows)
