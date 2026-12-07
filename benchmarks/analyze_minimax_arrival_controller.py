"""Summarize diagnostic rank-zero controller and host-tick events in a fixed window."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def _numeric_summary(values):
    if not values:
        return dict(count=0, min=None, median=None, max=None)
    return dict(count=len(values), min=min(values), median=median(values), max=max(values))


def summarize(rows, start_ns, end_ns):
    """Use emitter timestamps for [start_ns, end_ns), including on tick records."""
    if not 0 <= start_ns < end_ns:
        raise ValueError("expected a nonempty nonnegative half-open window")
    decisions, ticks, samples = [], [], []
    for row in rows:
        if not start_ns <= row["time_ns"] < end_ns:
            continue
        if row.get("rank") != 0:
            raise ValueError("expected rank-zero events")
        if row["event"] == "arrival_controller_probe":
            decisions.append(row)
        elif row["event"] == "arrival_runtime_tick_probe":
            ticks.append(row)
        elif row["event"] == "sample":
            samples.append(row)

    guard = [row for row in decisions if row.get("guard_input") is not None and row.get("guard_output") is not None]
    rejected_t0 = [row for row in guard if row["guard_input"][0] > row["level"] and row["guard_output"][0] == 0]
    fits = [row["base_intercept_ms"] for row in decisions if row.get("base_intercept_ms") is not None]
    zero_intercepts = sum(value == 0 for value in fits)
    native_labels, observation_labels = Counter(), Counter()
    candidate_rates = defaultdict(list)
    for row in ticks:
        before = row.get("before") or {}
        if (row.get("step_ms_added_count") == 1 and before.get("last_is_decode") is True
                and before.get("last_request_count") is not None and before.get("level") is not None):
            native_labels[f"level{before['level']}/B{before['last_request_count']}"] += 1
    for row in decisions:
        if row.get("step_ms") is not None:
            observation_labels[f"level{row['level']}/B{row['running']}"] += 1
        for point in row.get("evaluated_operating_points", ()):
            if point.get("predicted_tokens_per_s") is not None:
                candidate_rates[f"level{point['level']}/B{point['batch']}"].append(point["predicted_tokens_per_s"])

    components = {}
    snapshots = [(row.get("scheduler_snapshot") or {}).get("queue_counts") for row in decisions]
    snapshots = [snapshot for snapshot in snapshots if snapshot is not None]
    for name in sorted({name for snapshot in snapshots for name in snapshot}):
        components[name] = _numeric_summary([snapshot[name] for snapshot in snapshots if name in snapshot])

    example = next(iter(rejected_t0 or guard or decisions), None)
    representative = None
    if example is not None:
        representative = {key: example.get(key) for key in (
            "time_ns", "step", "busy", "pressure", "reason", "running", "waiting",
            "queued_need_rows", "logical_need_rows", "logical_watermark_rows", "level", "decision_level",
            "admission_cap", "base_intercept_ms", "base_slope_ms_per_request", "min_gain",
            "guard_input", "guard_output", "guard_points",
        )}
        representative["evaluated_operating_points"] = [
            {key: point.get(key) for key in (
                "level", "batch", "max_batch", "base_ms", "offload_ms", "predicted_tokens_per_s",
            )} for point in example.get("evaluated_operating_points", ())
        ]
    return dict(
        window=dict(start_ns=start_ns, end_ns=end_ns, timestamp="event emission"),
        tick_count=len(ticks), decision_count=len(decisions), queue_sample_count=len(samples),
        busy_decisions=sum(row.get("busy") is True for row in decisions),
        pressure_decisions=sum(row.get("pressure") is True for row in decisions),
        busy_and_pressure_decisions=sum(row.get("busy") is True and row.get("pressure") is True for row in decisions),
        decisions_by_reason=dict(Counter(row.get("reason", "unknown") for row in decisions)),
        controller_waiting=_numeric_summary([row["waiting"] for row in decisions]),
        scheduler_queued=_numeric_summary([row["server_queued"] for row in samples]),
        deduplicated_queue_components=components,
        guard_decisions=len(guard), guard_requested_higher_selected_t0=len(rejected_t0),
        intercept_available_decisions=len(fits), zero_intercept_decisions=zero_intercepts,
        zero_intercept_fraction=zero_intercepts / len(fits) if fits else None,
        raw_decode_steps_by_pre_tick_level_and_last_batch=dict(sorted(native_labels.items())),
        fit_observations_by_current_level_and_running_batch=dict(sorted(observation_labels.items())),
        batch_label_scope="Appended host intervals versus aggregate timings presented to the controller; no pairing or refit",
        predicted_candidate_tokens_per_s_by_level_and_batch={
            label: _numeric_summary(values) for label, values in sorted(candidate_rates.items())
        },
        prediction_scope="Controller model estimates; no measured offload gain",
        representative_decision=representative,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--start-ns", required=True, type=int)
    parser.add_argument("--end-ns", required=True, type=int)
    args = parser.parse_args()
    with args.events.open(encoding="utf-8") as handle:
        report = summarize((json.loads(line) for line in handle if line.endswith("\n")),
                           args.start_ns, args.end_ns)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
