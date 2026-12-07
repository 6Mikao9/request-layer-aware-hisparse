"""Qualify measured pressure from virtual-PD worker telemetry."""

from bisect import bisect_right
from collections import Counter


NS = 1_000_000_000
TP = 8
LAYERS = 60
OFFLOADED, RESIDENT = 0, 1


def _split(rows, rank):
    streams = {event: [] for event in ("layer_state", "sample", "decode_histogram")}
    previous = -1
    for row in rows:
        stamp = row["time_ns"]
        if row["rank"] != rank or type(stamp) is not int or stamp < 0 or stamp < previous:
            raise ValueError("invalid worker rank or monotonic event order")
        previous = stamp
        if row["event"] in streams:
            streams[row["event"]].append(row)
    return streams


def _mask(row):
    layers = row["layers"]
    if not layers:
        return ()
    if len(layers) != LAYERS or any(type(mode) is not int or mode not in (RESIDENT, OFFLOADED)
                                   for mode in layers):
        raise ValueError("invalid recorded layer modes")
    return tuple(layers)


def _histogram(rows, start, stop, graph_buckets):
    previous = None
    counts = Counter()
    graph = overlap = True
    intervals = 0
    for row in rows:
        stamp = row["time_ns"]
        if previous is not None and start <= previous < stamp <= stop:
            intervals += 1
            for actual, bucket, full, disabled, count in row["rows"]:
                if (type(actual) is not int or actual <= 0 or type(count) is not int or count <= 0
                        or type(full) is not bool or type(disabled) is not bool
                        or (full and (type(bucket) is not int or bucket < actual
                                     or (graph_buckets is not None and bucket not in graph_buckets)))
                        or (not full and bucket is not None)):
                    raise ValueError("invalid measured decode histogram")
                counts[actual] += count
                graph &= full
                overlap &= not disabled
        previous = stamp
    return dict(flush_intervals=intervals, actual_batch_steps=dict(sorted(counts.items())),
                graph=bool(counts) and graph, native_overlap=bool(counts) and overlap)


def summarize_pressure(events_by_rank, *, start_ns, stop_ns, throughput_point, graph_buckets=None):
    """Classify only the measured window. Old warmup state is context, not evidence."""
    if (type(start_ns) is not int or type(stop_ns) is not int or not 0 <= start_ns < stop_ns
            or set(events_by_rank) != set(range(TP))):
        raise ValueError("expected a measured interval and eight rank event streams")
    streams = [_split(events_by_rank[rank], rank) for rank in range(TP)]
    samples = streams[0]["sample"]
    times = [row["time_ns"] for row in samples]
    if times != sorted(set(times)):
        raise ValueError("samples must increase strictly")
    lo = bisect_right(times, start_ns) - 1
    hi = bisect_right(times, stop_ns - 1)
    coverage = (lo >= 0 and hi < len(times)
                and all(0 < times[i + 1] - times[i] <= NS for i in range(lo, hi)))
    reasons = []
    if not coverage:
        reasons.append("insufficient_measured_sample_coverage")
    bracket_end = times[hi] if coverage else stop_ns
    first_masks, transition_ranks, boundary_ranks, rank_batches = [], [], [], []
    for rank, stream in enumerate(streams):
        rows = stream["layer_state"]
        first = bisect_right([row["time_ns"] for row in rows], start_ns) - 1
        mask = _mask(rows[first]) if first >= 0 else None
        first_masks.append(mask)
        for row in rows[first + 1:]:
            stamp = row["time_ns"]
            if stamp > bracket_end:
                break
            different = _mask(row) != mask
            if different and stamp < stop_ns:
                transition_ranks.append(rank)
            if different and stamp >= stop_ns:
                boundary_ranks.append(rank)
        rank_batches.append(_histogram(stream["decode_histogram"], start_ns, stop_ns, graph_buckets))
    if any(mask is None for mask in first_masks):
        reasons.append("missing_rank_layer_state")
    if any(mask != first_masks[0] for mask in first_masks[1:]):
        reasons.append("rank_layer_state_disagreement")
    if transition_ranks:
        reasons.append("measured_layer_transition")
    if boundary_ranks:
        reasons.append("end_boundary_layer_transition_uncertain")

    totals = Counter()
    observed_levels, active_batches, queues = set(), [], []
    active_mixed_ns = mixed_ns = 0
    if coverage:
        for i in range(lo, hi):
            row = samples[i]
            active, queued, level, count = (
                row[key] for key in ("active", "server_queued", "level", "offloaded_layers"))
            if (any(type(n) is not int or n < 0 for n in (active, queued, level, count))
                    or count > LAYERS):
                raise ValueError("invalid measured sample counters")
            elapsed = min(stop_ns, times[i + 1]) - max(start_ns, times[i])
            observed_levels.add(level)
            active_batches.append(active)
            queues.append(queued)
            totals[count] += elapsed
            if 0 < count < LAYERS:
                mixed_ns += elapsed
                if active:
                    active_mixed_ns += elapsed
    width = stop_ns - start_ns
    expected_count = (first_masks[0].count(OFFLOADED) if first_masks[0] is not None else None)
    if coverage and (len(observed_levels) != 1 or len(totals) != 1 or expected_count not in totals):
        reasons.append("measured_sample_state_changed_or_inconsistent")
    stable_state = not reasons
    if expected_count not in range(1, LAYERS) or active_mixed_ns < 0.9 * width:
        reasons.append("insufficient_sustained_active_mixed_pressure")
    if not all(row["graph"] and row["native_overlap"] for row in rank_batches):
        reasons.append("missing_measured_full_graph_or_overlap_evidence")
    if throughput_point.get("stable") is not True:
        reasons.append("throughput_window_unstable")
    return dict(selection_pressure_eligible=not reasons, reasons=reasons,
                stable_layer_state=stable_state, samples_covered=coverage,
                queue_growth_overload="overload_queue_growth" in throughput_point.get("reasons", ()),
                transition_ranks=sorted(set(transition_ranks)),
                uncertain_boundary_ranks=sorted(set(boundary_ranks)),
                offloaded_layer_lists_by_rank=[
                    None if mask is None else [i for i, mode in enumerate(mask) if mode == OFFLOADED]
                    for mask in first_masks],
                sampled_levels=sorted(observed_levels),
                offload_seconds_by_layer_count={key: value / NS for key, value in sorted(totals.items())},
                mixed_fraction=mixed_ns / width if coverage else None,
                active_mixed_fraction=active_mixed_ns / width if coverage else None,
                scheduler_active_range=[min(active_batches), max(active_batches)] if active_batches else None,
                server_queue_range=[min(queues), max(queues)] if queues else None,
                actual_batch_by_rank=rank_batches,
                actual_batch_scope="decode histogram intervals fully inside measured window")
