"""Analyze finite-window SSE output flatness without changing the run verdict."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.minimax_arrival_control_evidence import _read, _verify_intake, _verify_plan
from benchmarks.minimax_arrival_steady import NS, _reject_profiled, summarize
from benchmarks.plot_minimax_arrival_curves import _clean, _independent, aggregate as aggregate_curves


BIN_SECONDS = 10
BINS = 12
EDGE_BINS = 3
MAX_BIN_DEVIATION = Fraction(1, 10)
MAX_EDGE_DIFFERENCE = Fraction(1, 20)


def output_flatness(trace):
    """Attribute every fresh token to its observed SSE timestamp."""
    start, stop = (trace["measured"][key] for key in ("start_ns", "end_ns"))
    if stop - start != BINS * BIN_SECONDS * NS or trace.get("precheck_skipped") is not False:
        raise ValueError("output flatness requires one full 120-second measured offer")
    if trace.get("decode_tokens_per_request") != 512:
        raise ValueError("expected fixed 512-token continuations")
    measured = summarize(trace, warmup_ns=start - trace["offer"]["start_ns"],
                         window_ns=stop - start, bins=BINS)
    counts = measured["bin_counts"]
    tokens = counts["tokens"]
    total = sum(tokens)
    head, tail = sum(tokens[:EDGE_BINS]), sum(tokens[-EDGE_BINS:])
    # Compare integer token counts so exact threshold equality is reproducible.
    max_scaled_bin_error = max(abs(BINS * count - total) for count in tokens)
    scaled_edge_error = BINS * abs(tail - head)
    bin_pass = total > 0 and max_scaled_bin_error <= MAX_BIN_DEVIATION * total
    edge_pass = total > 0 and scaled_edge_error <= MAX_EDGE_DIFFERENCE * EDGE_BINS * total

    edges = [start + i * BIN_SECONDS * NS for i in range(1, BINS)]
    crossing = [0] * len(edges)
    for row in trace["requests"]:
        previous, previous_total = row["sent_ns"], 0
        for stamp, cumulative in row["events"]:
            delta = cumulative - previous_total
            if delta > 1:
                for index, edge in enumerate(edges):
                    if previous < edge <= stamp:
                        crossing[index] += delta
            previous, previous_total = stamp, cumulative
    return dict(
        flat=bool(bin_pass and edge_pass), bins_pass=bin_pass, head_tail_pass=edge_pass,
        output_tokens_s=total / (BINS * BIN_SECONDS),
        bin_counts=counts, bin_output_tokens_s=[count / BIN_SECONDS for count in tokens],
        max_relative_bin_deviation=max_scaled_bin_error / total if total else None,
        head_output_tokens_s=head / (EDGE_BINS * BIN_SECONDS),
        tail_output_tokens_s=tail / (EDGE_BINS * BIN_SECONDS),
        tail_minus_head_tokens_s=(tail - head) / (EDGE_BINS * BIN_SECONDS),
        relative_head_tail_difference=scaled_edge_error / (EDGE_BINS * total) if total else None,
        coalesced_sse_tokens_crossing_internal_edges=crossing,
        coalesced_sse_intervals=measured["coalesced_intervals"],
        coalesced_sse_intervals_crossing_window_boundary=measured["boundary_coalesced_intervals"],
    )


def analyze(root, *, rates=None):
    preparation_path = root / "arrival-plan.json"
    prep, prep_sha = _read(preparation_path)
    independent = _independent(prep)
    if independent:
        # Reuse the independent chart's full budget, qualification, native
        # intake, residency and artifact checks without rendering a chart.
        _clean(prep)
        verified_curve = aggregate_curves([root])
        verified_points = {row["target_rps"]: row for row in verified_curve["points"]}
    else:
        _reject_profiled(prep, preparation_path)
    completed, _ = _read(root / "arrival-complete.json")
    if independent:
        _clean(completed)
    else:
        _reject_profiled(completed)
    if completed["preparation"] != prep:
        raise ValueError("completion and preparation differ")
    original = {row["target_rps"]: row for row in completed["points"]}
    selected = sorted(original) if rates is None else rates
    if not selected or len(set(selected)) != len(selected) or any(rate not in original for rate in selected):
        raise ValueError("requested rates must identify completed formal measured points")
    rank_zero_path = root / "arrival-events" / "arrival-rank-0.jsonl"
    raw_events = rank_zero_path.read_bytes()
    rank_zero = [json.loads(line) for line in raw_events.splitlines()]
    if any(row["rank"] != 0 for row in rank_zero):
        raise ValueError("expected native rank-zero events")
    points = []
    for rate in selected:
        directory = root / f"point-{prep['rates'].index(rate):02d}"
        source, summary_sha = _read(directory / "summary.json")
        trace, trace_sha = _read(directory / "private-trace.json")
        drain, drain_sha = _read(directory / "drain-receipt.json")
        if independent:
            for value in (source, trace, drain):
                _clean(value)
            if (directory / "arrival-nsight-capture.json").exists():
                raise ValueError("profiled observations cannot enter output flatness analysis")
            if verified_points[rate]["status"] not in ("steady", "overload"):
                raise ValueError("independent A point failed its formal capacity validation")
        else:
            _reject_profiled(trace, directory / "private-trace.json")
            _reject_profiled(source, directory / "summary.json")
        if (source != original[rate] or source.get("history_only") is True
                or rate in prep.get("history_only_rates", ())
                or source["arm"] != prep["series"] or trace["arm"] != prep["series"]
                or source["target_rps"] != trace["target_rps"] or trace["target_rps"] != rate):
            raise ValueError("point does not match its original formal summary")
        plan_sha = _verify_plan(prep, trace, preparation_path)
        _verify_intake(trace, rank_zero)
        if (trace["drained"] is not True or not all(drain[key] is True
                for key in ("complete", "client_complete", "server_empty"))
                or drain["expected_requests"] != trace["planned_requests"]
                or sum(row["successful"] for row in trace["requests"]) != drain["successful_requests"]
                or drain["successful_requests"] != drain["expected_requests"]
                or drain["last_completion_ns"] != max(row["completed_ns"] for row in trace["requests"])
                or any(row["received_ns"] is None for row in trace["requests"])):
            raise ValueError("expected full native intake and drain receipts")
        flatness = output_flatness(trace)
        if flatness["output_tokens_s"] != source["observed_tokens_s"]:
            raise ValueError("recomputed SSE output differs from the original observation")
        point = dict(
            arm=source["arm"], target_rps=rate, served_output=flatness,
            original_verdict=dict(
                stable=source["stable"], steady_tokens_s=source["steady_tokens_s"], reasons=source["reasons"],
                flow_balance={key: source["flow_balance"][key] for key in (
                    "arrival_boundary", "arrivals_minus_completions", "arrivals_minus_completions_by_bin",
                    "queued_last_minus_first_third_mean",
                )}, server_received_rps=source["server_received_rps"],
                completion_rps=source["completion_rps"],
            ),
            evidence_sha256=dict(summary=summary_sha, point_plan=plan_sha, private_trace=trace_sha,
                                 drain=drain_sha),
        )
        if independent:
            point["independent_capacity_status"] = verified_points[rate]["status"]
        points.append(point)
    report = dict(
        schema="minimax-arrival-output-flatness-v1", preparation_sha256=prep_sha,
        rank_zero_events_sha256=sha256(raw_events).hexdigest(),
        method=dict(bin_seconds=BIN_SECONDS, bins=BINS, head_tail_bins=EDGE_BINS,
                    max_relative_bin_deviation=float(MAX_BIN_DEVIATION),
                    max_relative_head_tail_difference=float(MAX_EDGE_DIFFERENCE)),
        scope="finite-window client SSE output; independent of queue sustainability and SLO",
        points=points,
    )
    if independent:
        report.update(comparison_scope=verified_curve["comparison_scope"], selection_contrast=False)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="private arrival run directory")
    parser.add_argument("--rate", type=float, action="append", help="select one or more completed rates")
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.root, rates=args.rate), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
