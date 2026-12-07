"""Classify completed MiniMax residency trials with explicit rank timelines.

Input is a JSON array of private trial summaries. Each trial identifies one
arm, series_sha256, tp, batch, ordered input_sha256 list, status and ranks.
The series digest binds the settings shared across the batch search, including
the policy, Graph capture configuration, and measurement window.

For a completed trial, each rank row supplies its rank, import_readbacks, import_state,
decode_steps, actual_batch, full_graph_ordinals, and either step_states
({ordinal, offloaded_units, total_units}) or a transition_trace. A complete
transition_trace has a first_decode state at ordinal 1, complete_through,
and every committed change in committed; its ordinal is the first decode
affected by that commit. Endpoints alone do not establish coverage.

Use the same unit throughout a series: main-history rows for C, model layers
for D/E. These measure placement and do not count transferred bytes.
"""

import argparse
import json
from pathlib import Path
import re


WARM = 32
MEASURED = 256
DECODE = 512


def _state(row):
    offloaded, total = row["offloaded_units"], row["total_units"]
    if (type(offloaded) is not int or type(total) is not int
            or total <= 0 or not 0 <= offloaded <= total):
        raise ValueError("invalid residency observation")
    return offloaded, total


def _placement(state):
    offloaded, total = state
    if offloaded == 0:
        return "all-resident"
    if offloaded == total:
        return "all-offloaded"
    return "mixed"


def _timeline(row):
    steps = row.get("step_states")
    trace = row.get("transition_trace")
    if steps is not None and trace is not None:
        raise ValueError("multiple residency timeline sources for one rank")
    if steps is not None:
        if [item["ordinal"] for item in steps] != list(range(1, DECODE + 1)):
            return None
        return [_state(item) for item in steps]
    if not trace or trace.get("complete_through") != DECODE:
        return None
    initial, commits = trace.get("first_decode"), trace.get("committed")
    if not initial or initial.get("ordinal") != 1 or commits is None:
        return None
    ordinals = [item["ordinal"] for item in commits]
    if sorted(set(ordinals)) != ordinals or any(not 2 <= n <= DECODE for n in ordinals):
        raise ValueError("invalid committed residency change order")
    by_ordinal = {item["ordinal"]: _state(item) for item in commits}
    state = _state(initial)
    decoded = []
    for ordinal in range(1, DECODE + 1):
        state = by_ordinal.get(ordinal, state)
        decoded.append(state)
    return decoded


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def classify(trial, *, supported_tp=(4,)):
    batch, tp = trial["batch"], trial["tp"]
    inputs = trial["input_sha256"]
    if (trial["arm"] not in ("C", "D", "E") or tp not in supported_tp or type(batch) is not int
            or batch < 1 or not _digest(trial["series_sha256"]) or len(inputs) != batch
            or any(not _digest(value) for value in inputs) or len(set(inputs)) != batch):
        raise ValueError("invalid residency trial identity")
    result = dict(batch=batch)
    if trial["status"] != "completed":
        return dict(result, placement="unknown", reason=trial["status"])
    ranks = trial.get("ranks", [])
    if sorted(rank["rank"] for rank in ranks) != list(range(tp)):
        return dict(result, placement="unknown", reason="incomplete distinct rank receipts")
    timelines, imported = [], []
    for rank in sorted(ranks, key=lambda item: item["rank"]):
        if (rank.get("import_readbacks") != batch or rank.get("decode_steps") != DECODE
                or rank.get("actual_batch") != batch
                or not set(range(WARM + 1, WARM + MEASURED + 1))
                <= set(rank.get("full_graph_ordinals", []))):
            return dict(result, placement="unknown", reason="incomplete import or full-batch Graph evidence")
        timeline = _timeline(rank)
        if timeline is None or rank.get("import_state") is None:
            return dict(result, placement="unknown", reason="incomplete rank residency timeline")
        timelines.append(timeline)
        imported.append(_state(rank["import_state"]))
    if trial["arm"] != "C" and (
        any(timeline != timelines[0] for timeline in timelines[1:]) or len(set(imported)) != 1
    ):
        return dict(result, placement="unknown", reason="ranks disagree on residency")

    def system_placement(states):
        return _placement(tuple(map(sum, zip(*states))))

    timeline = [system_placement(states) for states in zip(*timelines)]
    first_mixed = timeline.index("mixed") + 1 if "mixed" in timeline else None
    import_placement = system_placement(imported)
    if first_mixed is not None:
        placement = "mixed"
    elif set(timeline) != {"all-resident"}:
        placement = "all-offloaded-observed"
    elif import_placement != "all-resident":
        placement = "nonresident-import-only"
    else:
        placement = "all-resident"
    mixed_ranks = []
    critical_rank = None
    if first_mixed is not None:
        states = [timeline[first_mixed - 1] for timeline in timelines]
        mixed_ranks = [rank for rank, (offloaded, _) in enumerate(states) if offloaded > 0]
        critical_rank = max(mixed_ranks, key=lambda rank: states[rank][0] / states[rank][1])
    return dict(result, placement=placement,
                import_placement=import_placement, first_decode=timeline[0],
                first_mixed_ordinal=first_mixed,
                ranks_first_mixed=mixed_ranks, highest_offload_rank_at_first_mixed=critical_rank,
                steady_states=sorted(set(timeline[WARM:WARM + MEASURED])))


def summarize(trials):
    if not trials:
        raise ValueError("no residency trials")
    ordered = sorted(trials, key=lambda trial: trial["batch"])
    results = [classify(trial) for trial in ordered]
    base = ordered[0]
    for left, right in zip(ordered, ordered[1:]):
        if (left["batch"] == right["batch"]
                or left["input_sha256"] != right["input_sha256"][:left["batch"]]):
            raise ValueError("trials must be unique nested batch prefixes")
    if any((trial["arm"], trial["tp"], trial["series_sha256"])
           != (base["arm"], base["tp"], base["series_sha256"]) for trial in ordered):
        raise ValueError("mixed arm or search settings")
    decisive = [row for row in results if row["placement"] in ("all-resident", "mixed")]
    first_mixed = next((row["batch"] for row in decisive if row["placement"] == "mixed"), None)
    reversals = [row["batch"] for row in decisive if row["placement"] == "all-resident"
                 and first_mixed is not None and row["batch"] > first_mixed]
    brackets = []
    boundary = None
    for lower, upper in zip(decisive, decisive[1:]):
        if (lower["placement"], upper["placement"]) != ("all-resident", "mixed"):
            continue
        lo, hi = lower["batch"], upper["batch"]
        adjacent = hi == lo + 1
        brackets.append(dict(resident_B=lo, mixed_B=hi, adjacent=adjacent,
                             interior_attempted_B=[row["batch"] for row in results if lo < row["batch"] < hi]))
        if adjacent and boundary is None:
            boundary = dict(previous_all_resident_B=lo, first_mixed_B=hi,
                            first_mixed_ordinal=upper["first_mixed_ordinal"],
                            ranks_first_mixed=upper["ranks_first_mixed"],
                            highest_offload_rank_at_first_mixed=upper["highest_offload_rank_at_first_mixed"])
    scope_start = base["batch"]
    return dict(arm=base["arm"], tp=base["tp"], series_sha256=base["series_sha256"],
                boundary_scope="observed brackets on sorted nested cohorts; no inference for untested B",
                searched_from_B=scope_start,
                lower_B_outside_search=[1, scope_start - 1] if scope_start > 1 else None,
                attempted_B=[row["batch"] for row in results],
                observed_B=[row["batch"] for row in results if row["placement"] != "unknown"],
                first_observed_mixed_B=first_mixed, nonmonotonic_observed=bool(reversals),
                resident_B_above_first_mixed=reversals, brackets=brackets,
                boundary=boundary, trials=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.summaries.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
