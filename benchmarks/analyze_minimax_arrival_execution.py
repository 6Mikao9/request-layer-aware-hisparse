"""Summarize per-rank execution histograms in verified independent A windows."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.analyze_minimax_arrival_output_flatness import analyze as verify_run
from benchmarks.minimax_arrival_control_evidence import _read


def _decode_rows(row, buckets):
    for actual, bucket, full, disabled, count in row["rows"]:
        if (type(actual) is not int or actual <= 0 or type(count) is not int or count <= 0
                or type(full) is not bool or type(disabled) is not bool
                or (full and (type(bucket) is not int or bucket not in buckets or actual > bucket))
                or (not full and bucket is not None)):
            raise ValueError("invalid decode histogram row")
        yield actual, bucket, full, disabled, count


def execution_window(events, rank, start, stop, buckets):
    """A flush covers work since the preceding flush, with unknown exact step timestamps."""
    if not 0 <= start < stop:
        raise ValueError("invalid measured window")
    hist = Counter()
    included, edges = 0, Counter()
    first_start, last_stop = None, None
    previous_event, previous_flush = -1, None
    pre_window_flush_seen = post_window_flush_seen = False
    active, queue = Counter(), Counter()
    for row in events:
        stamp = row["time_ns"]
        if (type(stamp) is not int or stamp < 0 or stamp < previous_event
                or type(row["rank"]) is not int or row["rank"] != rank):
            raise ValueError("invalid event rank or monotonic chronology")
        previous_event = stamp
        if row["event"] == "sample" and rank == 0 and start <= stamp < stop:
            if any(type(row[key]) is not int or row[key] < 0 for key in ("active", "server_queued")):
                raise ValueError("invalid native queue sample")
            active[row["active"]] += 1
            queue[row["server_queued"]] += 1
        if row["event"] != "decode_histogram":
            continue
        if previous_flush is not None and stamp <= previous_flush:
            raise ValueError("decode flush timestamps must be strictly increasing")
        rows = list(_decode_rows(row, buckets))
        if not rows:
            raise ValueError("empty decode histogram flush")
        pre_window_flush_seen |= stamp < start
        post_window_flush_seen |= stamp >= stop
        if stamp >= start and (previous_flush is None or previous_flush < stop):
            if previous_flush is not None and previous_flush >= start and stamp < stop:
                included += 1
                if first_start is None:
                    first_start = previous_flush
                last_stop = stamp
                for actual, bucket, full, disabled, count in rows:
                    hist[actual, bucket, full, disabled] += count
            else:
                if previous_flush is None:
                    edge = "unknown_start"
                elif previous_flush < start and stamp >= stop:
                    edge = "both"
                elif previous_flush < start:
                    edge = "left"
                else:
                    edge = "right"
                edges[edge, "flushes"] += 1
                edges[edge, "steps"] += sum(row[-1] for row in rows)
        previous_flush = stamp

    steps = sum(hist.values())
    total_actual = sum(actual * count for (actual, _, _, _), count in hist.items())
    graph = sum(count for (_, _, full, _), count in hist.items() if full)
    overlap = sum(count for (_, _, _, disabled), count in hist.items() if not disabled)
    graph_slots = sum(bucket * count for (_, bucket, full, _), count in hist.items() if full)
    real_graph_slots = sum(actual * count for (actual, _, full, _), count in hist.items() if full)
    return dict(
        rank=rank, measured_steps_covered_by_complete_flushes=steps, included_flushes=included,
        pre_window_flush_seen=pre_window_flush_seen, post_window_flush_seen=post_window_flush_seen,
        discarded_edges={edge: {metric: edges[edge, metric] for metric in ("flushes", "steps")}
                         for edge in ("left", "right", "both", "unknown_start")},
        first_included_interval_start_ns_relative=None if first_start is None else first_start - start,
        last_included_flush_ns_relative=None if last_stop is None else last_stop - start,
        step_weighted_actual_batch=total_actual / steps if steps else None,
        full_graph_steps=graph, native_overlap_steps=overlap,
        full_graph_fraction=graph / steps if steps else None,
        native_overlap_fraction=overlap / steps if steps else None,
        full_graph_slots=graph_slots, full_graph_padded_slots=graph_slots - real_graph_slots,
        full_graph_padding_fraction=(graph_slots - real_graph_slots) / graph_slots if graph_slots else None,
        actual_batch_by_graph_bucket=[
            dict(actual_batch=actual, graph_bucket=bucket, full_graph=full,
                 native_overlap=not disabled, steps=count)
            for (actual, bucket, full, disabled), count in sorted(
                hist.items(), key=lambda item: (item[0][0], item[0][1] or 0, item[0][2:]))
        ],
        rank_zero_queue_samples=None if rank else dict(
            count=sum(active.values()), active_by_sample_count=dict(sorted(active.items())),
            server_queued_by_sample_count=dict(sorted(queue.items())),
        ),
    )


def analyze(root, *, rates=None):
    verified = verify_run(root, rates=rates)
    if (verified.get("comparison_scope") != "independent_resident_capacity"
            or verified.get("selection_contrast") is not False):
        raise ValueError("expected an independent A-only capacity run")
    prep, prep_sha = _read(root / "arrival-plan.json")
    if prep_sha != verified["preparation_sha256"]:
        raise ValueError("run preparation changed during analysis")
    logs, log_hashes = [], []
    for rank in range(8):
        raw = (root / "arrival-events" / f"arrival-rank-{rank}.jsonl").read_bytes()
        logs.append([json.loads(line) for line in raw.splitlines()])
        log_hashes.append(sha256(raw).hexdigest())
    if log_hashes[0] != verified["rank_zero_events_sha256"]:
        raise ValueError("rank-zero events changed during analysis")
    points = []
    for point in verified["points"]:
        rate = point["target_rps"]
        trace, digest = _read(root / f"point-{prep['rates'].index(rate):02d}" / "private-trace.json")
        if digest != point["evidence_sha256"]["private_trace"]:
            raise ValueError("point trace changed during analysis")
        start, stop = (trace["measured"][name] for name in ("start_ns", "end_ns"))
        ranks = [execution_window(events, rank, start, stop, prep["graph_buckets"])
                 for rank, events in enumerate(logs)]
        if any(not row["included_flushes"] for row in ranks):
            raise ValueError("missing full histogram intervals on at least one TP rank")
        points.append(dict(target_rps=rate, measured_duration_ns=stop - start,
                           capacity_status=point["independent_capacity_status"], ranks=ranks))
    return dict(
        schema="minimax-arrival-execution-v1", comparison_scope=verified["comparison_scope"],
        selection_contrast=False, preparation_sha256=prep_sha, rank_events_sha256=log_hashes,
        boundary_rule="adjacent decode histogram flush timestamps must both lie in the measured window",
        padding_basis="unoccupied slots divided by total captured slots in full-Graph replays",
        scope="TP ranks share one execution; flush timestamps do not measure GPU time",
        points=points,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="private independent A arrival directory")
    parser.add_argument("--rate", action="append", type=float, help="select one or more completed rates")
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.root, rates=args.rate), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
