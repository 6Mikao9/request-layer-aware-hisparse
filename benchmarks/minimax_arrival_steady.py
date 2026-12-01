"""Summarize token arrival traces on a fixed open-loop observation window."""

import argparse
from bisect import bisect_right
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from statistics import mean


SCHEMA = "minimax-arrival-trace-v1"
NS = 1_000_000_000
ARMS = ("A", "D", "R")
SERIES = ("server_queued", "active", "client_pending")


def _counter(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer counter or timestamp")
    return value


def _sustained_rise(averages):
    """Look for a multi-bin rise above small queue-count jitter."""
    differences = [b - a for a, b in zip(averages, averages[1:])]
    edge_bins = max(1, len(averages) // 3)
    drift = mean(averages[-edge_bins:]) - mean(averages[:edge_bins])
    rises = sum(delta > 0 for delta in differences)
    falls = sum(delta < 0 for delta in differences)
    return drift, drift >= 2 and rises >= len(averages) // 2 and rises > falls


def summarize(trace, *, warmup_ns, window_ns, bins=6):
    """Use a half-open interval and attribute each SSE delta at its observation time."""
    arm, target = trace["arm"], trace["target_rps"]
    if (trace["schema"] != SCHEMA or arm not in ARMS or type(target) not in (float, int)
            or not math.isfinite(target) or target <= 0 or trace.get("decode_only") is not True
            or trace.get("boundary_tokens_excluded") is not True):
        raise ValueError("invalid arm, target rate, or trace schema")
    offer = trace["offer"]
    offer_start, offer_end = map(_counter, (offer["start_ns"], offer["end_ns"]))
    start = offer_start + _counter(warmup_ns)
    stop = start + _counter(window_ns)
    if bins < 3 or window_ns < bins or not offer_start < start < stop <= offer_end:
        raise ValueError("window requires warmup and must end within the open-loop offer")
    if "measured" in trace:
        measured = trace["measured"]
        lo, hi = map(_counter, (measured["start_ns"], measured["end_ns"]))
        if not offer_start <= lo <= start < stop <= hi <= offer_end:
            raise ValueError("window must remain within the measured offer phase")
    edges = [start + i * window_ns // bins for i in range(bins + 1)]
    planned, sent, received, completed = ([0] * bins for _ in range(4))
    tokens = [0] * bins
    dispatch_lags = []
    coalesced = boundary_coalesced = 0
    server_receive_complete = True
    omissions = {"unsent": 0, "failed": 0, "unfinished": 0, "unconfirmed_server_receive": 0}
    offer_outcomes = {"unsent": 0, "failed": 0, "unfinished": 0, "successful": 0}

    def bin_at(timestamp):
        return bisect_right(edges, timestamp) - 1 if start <= timestamp < stop else None

    def count(counts, timestamp):
        index = bin_at(timestamp) if timestamp is not None else None
        if index is not None:
            counts[index] += 1

    for request in trace["requests"]:
        schedule = _counter(request["scheduled_ns"])
        dispatch, server_received, done = request["sent_ns"], request["received_ns"], request["completed_ns"]
        failed = request.get("failed_ns")
        if not offer_start <= schedule < offer_end:
            raise ValueError("scheduled time is outside the offer")
        if dispatch is not None and _counter(dispatch) < schedule:
            raise ValueError("dispatch precedes scheduled arrival")
        if dispatch is not None:
            dispatch_lags.append(dispatch - schedule)
        if failed is not None and (_counter(failed) < (dispatch if dispatch is not None else schedule)
                                   or done is not None):
            raise ValueError("inconsistent request failure timestamp")
        if type(request.get("successful")) is not bool or request["successful"] != (done is not None):
            raise ValueError("missing or inconsistent request success receipt")
        offer_outcomes["unsent"] += dispatch is None or dispatch >= offer_end
        offer_outcomes["failed"] += failed is not None
        offer_outcomes["unfinished"] += dispatch is not None and done is None and failed is None
        offer_outcomes["successful"] += done is not None
        if server_received is not None and (dispatch is None or _counter(server_received) < dispatch):
            raise ValueError("server reception precedes dispatch")
        if done is not None and (dispatch is None or _counter(done) < (server_received or dispatch)):
            raise ValueError("completion precedes dispatch")
        relevant = (start <= schedule < stop or
                    (dispatch is not None and dispatch < stop
                     and (done is None or done >= start) and (failed is None or failed >= start)))
        if relevant:
            omissions["unsent"] += dispatch is None or dispatch >= offer_end
            omissions["failed"] += failed is not None
            omissions["unfinished"] += dispatch is not None and done is None and failed is None
            omissions["unconfirmed_server_receive"] += dispatch is not None and server_received is None
        if dispatch is not None and dispatch < stop and server_received is None:
            server_receive_complete = False
        count(planned, schedule)
        count(sent, dispatch)
        count(received, server_received)
        count(completed, done)
        previous, total = dispatch, 0
        for timestamp, cumulative in request["events"]:
            timestamp, cumulative = _counter(timestamp), _counter(cumulative)
            if (previous is None or timestamp < previous or cumulative < total
                    or (done is not None and timestamp > done)
                    or (failed is not None and timestamp > failed)):
                raise ValueError("invalid cumulative token chronology")
            index = bin_at(timestamp)
            if cumulative - total > 1 and (previous < start <= timestamp
                                           or previous < stop <= timestamp):
                boundary_coalesced += 1
            if index is not None:
                tokens[index] += cumulative - total
                coalesced += cumulative - total > 1
            previous, total = timestamp, cumulative
        if "decode_tokens_per_request" in trace:
            expected_tokens = _counter(trace["decode_tokens_per_request"])
            if total > expected_tokens or (done is not None and total != expected_tokens):
                raise ValueError("request token count differs from the declared decode work")

    samples = trace["samples"]
    times = [_counter(row["time_ns"]) for row in samples]
    if times != sorted(set(times)):
        raise ValueError("queue samples must be strictly increasing")
    for row in samples:
        for field in SERIES:
            _counter(row[field])
    # Carry state forward up to a bounded sampling gap. A sample at stop
    # closes coverage but does not affect the measured state.
    left = bisect_right(times, start) - 1
    right = bisect_right(times, stop - 1)
    max_gap = window_ns // (2 * bins)
    covered = (left >= 0 and right < len(times)
               and all(b - a <= max_gap for a, b in zip(times[left:right], times[left + 1:right + 1])))
    arrivals = received if server_receive_complete else sent
    unmatched_arrivals = [a - d for a, d in zip(arrivals, completed, strict=True)]
    flow_delta = sum(unmatched_arrivals)
    queue = {}
    growth = []
    queue_drift = None
    if covered:
        for field in SERIES:
            averages = []
            for lo, hi in zip(edges, edges[1:]):
                value_ns = 0
                for i in range(bisect_right(times, lo) - 1, bisect_right(times, hi - 1)):
                    value_ns += samples[i][field] * (min(hi, times[i + 1]) - max(lo, times[i]))
                averages.append(value_ns / (hi - lo))
            queue[field] = averages
            limit = max(2, 0.05 * sum(planned))
            if (averages[-1] - averages[0] >= limit
                    and sum(b > a for a, b in zip(averages, averages[1:])) >= bins // 2):
                growth.append(field)
        queue_drift, queue_trend = _sustained_rise(queue["server_queued"])
        if (queue_trend and flow_delta >= 2
                and "server_queued" not in growth):
            growth.append("server_queued")

    seconds = window_ns / NS
    rates = [count * NS / (hi - lo) for count, lo, hi in zip(tokens, edges, edges[1:])]
    expected = target * seconds
    rate_tolerance = max(1, 0.10 * expected)
    count_tolerance = max(1, 0.10 * sum(sent))
    reasons = []
    if "planned_requests" in trace and _counter(trace["planned_requests"]) != len(trace["requests"]):
        reasons.append("client_trace_omits_planned_requests")
    if omissions["unsent"]:
        reasons.append("client_omitted_requests")
    if omissions["failed"]:
        reasons.append("failed_requests")
    if omissions["unfinished"]:
        reasons.append("unfinished_requests")
    if omissions["unconfirmed_server_receive"] and trace.get("server_receive_boundary"):
        reasons.append("missing_server_receive_receipts")
    if not covered:
        reasons.append("insufficient_queue_coverage")
    if abs(sum(planned) - expected) > rate_tolerance:
        reasons.append("schedule_differs_from_target")
    if sum(planned) - sum(sent) > count_tolerance or "client_pending" in growth:
        reasons.append("client_under_delivery")
    if sum(sent) - sum(planned) > count_tolerance:
        reasons.append("client_dispatch_catchup")
    if server_receive_complete and abs(sum(received) - sum(sent)) > count_tolerance:
        reasons.append("server_receive_rate_differs_from_dispatch")
    cadence = {}
    if "http_workers" in trace:
        # A dispatch more than one nominal interval late misses the next slot.
        # A bin can gain or lose one boundary request, or 10% at higher rates.
        lags = sorted(dispatch_lags)
        lag_limit = math.ceil(NS / target)
        bin_limits = [max(1, count // 10) for count in planned]
        deltas = [actual - expected for actual, expected in zip(received, planned, strict=True)]
        cadence = dict(arrival_cadence=dict(
            dispatch_lag_limit_ns=lag_limit, dispatch_lag_p95_ns=lags[math.ceil(0.95 * len(lags)) - 1] if lags else None,
            dispatch_lag_max_ns=lags[-1] if lags else None,
            received_minus_scheduled_by_bin=deltas if server_receive_complete else None,
            receive_count_tolerance_by_bin=bin_limits,
        ))
        if lags and lags[-1] > lag_limit:
            reasons.append("client_dispatch_lag_exceeds_interval")
        if server_receive_complete and any(abs(delta) > limit for delta, limit in zip(deltas, bin_limits, strict=True)):
            reasons.append("scheduler_receive_cadence_differs_from_plan")
    if trace.get("dispatch_failure"):
        reasons.append("client_dispatch_worker_start_failed")
    if "server_queued" in growth:
        reasons.append("overload_queue_growth")
    if "active" in growth:
        reasons.append("active_work_growth")
    if abs(sum(sent) - sum(completed)) > count_tolerance:
        reasons.append("completion_rate_differs_from_arrivals")
    if not sum(tokens) or not sum(sent) or min(rates) < 0.8 * mean(rates) or max(rates) > 1.2 * mean(rates):
        reasons.append("unstable_token_rate")
    return dict(arm=arm, target_rps=target, scheduled_rps=sum(planned) / seconds,
                client_dispatch_rps=sum(sent) / seconds,
                server_received_rps=sum(received) / seconds if server_receive_complete else None,
                completion_rps=sum(completed) / seconds,
                dispatch_minus_scheduled_rps=(sum(sent) - sum(planned)) / seconds,
                received_minus_dispatch_rps=(sum(received) - sum(sent)) / seconds
                if server_receive_complete else None,
                observed_tokens_s=sum(tokens) / seconds, stable=not reasons, reasons=reasons,
                steady_tokens_s=None if reasons else sum(tokens) / seconds,
                request_omissions=omissions, offer_outcomes=offer_outcomes,
                throughput_basis="client_observed_decode_token_delivery",
                coalesced_intervals=coalesced, boundary_coalesced_intervals=boundary_coalesced,
                growing_counters=growth, queue_bin_means=queue,
                flow_balance=dict(arrival_boundary="server_received" if server_receive_complete else "client_dispatch",
                                  arrivals_minus_completions=flow_delta,
                                  arrivals_minus_completions_by_bin=unmatched_arrivals,
                                  queued_last_minus_first_third_mean=queue_drift),
                bin_counts=dict(scheduled=planned, sent=sent,
                                received=received if server_receive_complete else None,
                                completed=completed, tokens=tokens), **cadence)


def _reject_profiled(record, source=None):
    preparation = record.get("preparation", {})
    for value in (record, preparation):
        if value.get("profiled", False) is not False or "nsight_capture" in value:
            raise ValueError("profiled arrival observations cannot be used for a clean curve")
        if value.get("comparison_scope") == "independent_resident_capacity":
            raise ValueError("standalone resident capacity requires its independent chart")
    history_only = record.get("history_only") is True
    if source is not None:
        for directory in (source.parent, source.parent.parent):
            marker = directory / "arrival-plan.json"
            if (directory / "arrival-nsight-capture.json").is_file():
                raise ValueError("profiled arrival observations cannot be used for a clean curve")
            if marker.is_file() and marker != source:
                plan = json.loads(marker.read_text(encoding="utf-8"))
                _reject_profiled(plan)
                history_only |= (plan.get("series") == record.get("arm")
                                 and record.get("target_rps") in plan.get("history_only_rates", ()))
    return history_only


def _plot_series(rows, arm, rates, x):
    xs, ys, overload = [], [], []
    for rate in rates:
        row = rows.get((arm, rate))
        if row is not None and row.get("history_only") is True:
            row = None
        value = None if row is None else row.get(x)
        if value is not None and row["stable"] is True and row.get("throughput_status", "steady") == "steady":
            xs.append(value)
            ys.append(row["steady_tokens_s"])
            continue
        xs.append(float("nan"))
        ys.append(float("nan"))
        if value is not None:
            reasons = set(row.get("reasons", ()))
            flow = {"overload_queue_growth", "active_work_growth",
                    "completion_rate_differs_from_arrivals", "unstable_token_rate"}
            verified = (row.get("throughput_status") == "verified_overload"
                        or ("throughput_status" not in row and "overload_queue_growth" in reasons
                            and reasons <= flow and row.get("flow_balance", {}).get(
                                "arrivals_minus_completions", 0) >= 2))
            if verified:
                overload.append((value, row["observed_tokens_s"]))
    return xs, ys, overload


def plot(points, output, *, planned_rates=()):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D

    styles = {
        "D": ("Automatic layer selection (D)", "#087e72", "o"),
        "R": ("Random layer selection (R)", "#a06316", "s"),
        "A": ("Fully resident (A)", "#3b5674", "^"),
    }
    rows = {}
    for point in points:
        _reject_profiled(point)
        key = (point["arm"], point["target_rps"])
        if key[0] not in styles or not math.isfinite(key[1]) or key[1] <= 0:
            raise ValueError("invalid plotted arm or planned rate")
        if key in rows and rows[key] != point:
            raise ValueError("multiple conflicting results for one arm and rate")
        rows[key] = point
    if not rows:
        raise ValueError("no observed arrival-rate points to plot")
    planned_rates = set(planned_rates)
    rates = sorted(planned_rates | {rate for _, rate in rows})
    have_receive = any(row.get("server_received_rps") is not None for row in rows.values())
    panels = [("target_rps", "Planned arrival rate (reqs/s)")]
    if have_receive:
        panels.append(("server_received_rps", "Verified server receive rate (reqs/s)"))
    figure, axes = plt.subplots(1, len(panels), figsize=(11 if have_receive else 7.2, 5.1),
                               squeeze=False, sharey=True)
    figure.suptitle("MiniMax TP8 open-loop decode", y=0.97, fontsize=15)
    any_overload = False
    for ax, (x, xlabel) in zip(axes[0], panels, strict=True):
        for arm, (_, color, marker) in styles.items():
            xs, ys, overload = _plot_series(rows, arm, rates, x)
            if overload:
                any_overload = True
                ax.scatter(*zip(*overload), color=color, marker="x", zorder=3)
            ax.plot(xs, ys, color=color, marker=marker, linewidth=1.7, markersize=6,
                    linestyle="-" if planned_rates else "none")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color="#e3e6e8", linewidth=0.7)
    axes[0, 0].set_ylabel("Steady decode throughput (tokens/s)")
    legend = [Line2D([], [], color=color, marker=marker, label=label)
              for arm, (label, color, marker) in styles.items() if any(key[0] == arm for key in rows)]
    if any_overload:
        legend.append(Line2D([], [], color="#3b3b3b", linestyle="none", marker="x",
                             label="Observed overload"))
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False)
    figure.subplots_adjust(top=0.73, bottom=0.26, left=0.1, right=0.97, wspace=0.12)
    figure.text(0.1, 0.10, "Client SSE decode delivery; warmup and drain excluded. "
                "Virtual PD admission and host/GPU import are timed.", fontsize=8)
    figure.text(0.1, 0.06, "Crosses show observed output under overload. "
                "Strict numerical qualification is unresolved.", fontsize=8)
    try:
        for path in ([output] if isinstance(output, (str, Path)) else output):
            figure.savefig(path, dpi=180)
    finally:
        plt.close(figure)


def _seconds_ns(value):
    try:
        scaled = Decimal(value) * NS
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError("expected seconds with nanosecond precision") from error
    if not scaled.is_finite() or scaled != scaled.to_integral_value() or scaled <= 0:
        raise argparse.ArgumentTypeError("expected positive seconds with nanosecond precision")
    return int(scaled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="*", type=Path)
    parser.add_argument("--summary", action="append", default=[], type=Path,
                        help="exported per-point summary.json or aggregate arrival-complete.json")
    parser.add_argument("--warmup-s", type=_seconds_ns)
    parser.add_argument("--window-s", type=_seconds_ns)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--plot", action="append", type=Path, help="repeat for PNG, PDF, or SVG exports")
    args = parser.parse_args()
    if not args.traces and not args.summary:
        parser.error("provide traces or at least one --summary")
    if args.traces and (args.warmup_s is None or args.window_s is None):
        parser.error("traces require --warmup-s and --window-s")
    rules = dict(warmup_ns=args.warmup_s, window_ns=args.window_s, bins=args.bins) if args.traces else {}
    points = []
    planned_rates = set()
    for path in args.traces:
        trace = json.loads(path.read_text(encoding="utf-8"))
        if not _reject_profiled(trace, path):
            points.append(summarize(trace, **rules))
    for path in args.summary:
        exported = json.loads(path.read_text(encoding="utf-8"))
        if _reject_profiled(exported, path):
            continue
        for point in exported.get("points", [exported]):
            if not _reject_profiled(point):
                points.append(point)
        planned_rates.update(exported.get("preparation", {}).get("rates", ()))
        planned_rates.update(exported.get("planned_rates", ()))
    print(json.dumps(dict(schema="minimax-arrival-steady-v1", window_rules=rules, points=points,
                          planned_rates=sorted(planned_rates)), indent=2))
    if args.plot:
        plot(points, args.plot, planned_rates=planned_rates)


if __name__ == "__main__":
    main()
