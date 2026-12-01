"""Separate fixed-window MiniMax client cadence from management-adjacent steps."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from benchmarks.pd_client_cadence import summarize


def _management(rows, ranks, first, last, guard):
    occurrences = Counter()
    grouped = defaultdict(dict)
    for row in rows:
        if row.get("event") != "hisparse_elastic_transition":
            continue
        decision = row["decision"]
        step = decision["step"]
        if type(step) is not int or step < 0:
            raise ValueError("invalid management decision step")
        if step == 0:
            continue
        rank, seconds = row["rank"], row["seconds"]
        if (type(rank) is not int or rank not in ranks or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds < 0
                or not isinstance(decision["reason"], str)):
            raise ValueError("invalid management rank receipt")
        occurrences[step, rank] += 1
        grouped[step, occurrences[step, rank]][rank] = row

    events = []
    for (step, occurrence), by_rank in sorted(grouped.items()):
        new_d = step + 1
        reasons = sorted({row["decision"]["reason"] for row in by_rank.values()})
        decisions = {tuple(sorted(row["decision"].items())) for row in by_rank.values()}
        complete = set(by_rank) == ranks and len(decisions) == 1
        maximum = max(row["seconds"] for row in by_rank.values())
        covered_first, covered_last = max(first, new_d-guard), min(last, new_d+guard-1)
        events.append(dict(
            decision_step=step, occurrence=occurrence, effective_d_ordinal=new_d,
            reason=reasons[0] if len(reasons)==1 else None, reasons_observed=reasons,
            rank_seconds={str(rank): row["seconds"] for rank,row in sorted(by_rank.items())},
            rank_status={str(rank): row.get("status") for rank,row in sorted(by_rank.items())},
            rank_evidence_complete=complete, missing_ranks=sorted(ranks-set(by_rank)),
            decisions_agree=len(decisions)==1, max_observed_rank_seconds=maximum,
            max_rank_seconds=maximum if complete else None,
            excluded_d_ordinals=[covered_first,covered_last] if covered_first<=covered_last else None,
        ))
    return events


def _intervals(exclusions, first, last):
    merged = []
    for lo,hi in sorted(exclusions):
        if merged and lo<=merged[-1][1]+1:
            merged[-1][1]=max(merged[-1][1],hi)
        else:
            merged.append([lo,hi])
    remaining = []
    for lo,hi in merged:
        if first<lo:
            remaining.append([first,lo-1])
        first=hi+1
    if first<=last:
        remaining.append([first,last])
    return merged, remaining


def _cadence(events, start, end):
    result=summarize(events,start,end-start)
    result.pop("frontier_ns")
    seconds=result["whole_window_seconds"]
    result["mean_wave_tpot_ms"]=seconds*1000/(end-start) if seconds else None
    return result


def _pooled_windows(windows):
    counts=[window["cadence"] for window in windows]
    seconds=[item["whole_window_seconds"] for item in counts]
    if not seconds or any(value is None or value<=0 for value in seconds):
        return None
    duration=sum(seconds)
    steps=sum(item["steps"] for item in counts)
    tokens=sum(item["nominal_progress_tokens"] for item in counts)
    received=sum(item["actual_window_received_tokens"] for item in counts)
    return dict(window_count=len(windows), steps=steps, whole_window_seconds=duration,
                mean_wave_tpot_ms=duration*1000/steps, nominal_progress_tokens=tokens,
                nominal_progress_tokens_s=tokens/duration, actual_received_tokens=received,
                actual_received_tokens_s=received/duration)


def regime_summary(events_by_arm, transitions_by_arm, window=(32,288), guard=8, expected_ranks=(0,1,2,3)):
    """Analyze an inclusive D-step experiment window specified by SSE frontiers.

    A window (32, 288) measures steps D33 through D288. Removing D161
    through D176 leaves frontier spans (32, 160) and (176, 288).
    """
    start,end=window
    ranks=set(expected_ranks)
    if (not events_by_arm or set(transitions_by_arm)-set(events_by_arm)
            or type(start) is not int or type(end) is not int or not 1<=start<end
            or type(guard) is not int or guard<1 or not ranks
            or any(type(rank) is not int or rank<0 for rank in ranks)):
        raise ValueError("invalid regime summary controls")
    if len({len(events) for events in events_by_arm.values()})!=1:
        raise ValueError("all arms must have the same offered batch")
    management = {
        arm: _management(transitions_by_arm.get(arm,()),ranks,start+1,end,guard)
        for arm in events_by_arm
    }
    excluded, remaining = _intervals(
        [event["excluded_d_ordinals"] for events in management.values() for event in events
         if event["excluded_d_ordinals"] is not None],start+1,end,
    )
    arms={}
    for arm,events in events_by_arm.items():
        windows=[dict(start_frontier_d_ordinal=lo-1,end_frontier_d_ordinal=hi,
                      cadence=_cadence(events,lo-1,hi)) for lo,hi in remaining]
        arms[arm]=dict(
            full_window_including_management=_cadence(events,start,end),
            management_events=management[arm],
            guard_excluded_windows=windows,
            pooled_guard_excluded_windows=_pooled_windows(windows),
        )
    return dict(
        schema="minimax-client-regime-v1",
        full_window_frontiers=[start,end],
        guard_steps=guard,
        guard_note="Heuristic exclusion by decision ordinal, not a kernel or Nsight boundary.",
        transition_duration_note="Seconds per rank; maximum is a rank-local duration, not a measured client stall.",
        excluded_d_ordinal_ranges=excluded,
        remaining_d_ordinal_ranges=remaining,
        expected_ranks=sorted(ranks),
        arms=arms,
    )


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="JSON with events_by_arm and transitions_by_arm")
    parser.add_argument("--window",type=int,nargs=2,default=(32,288),metavar=("START","END"))
    parser.add_argument("--guard",type=int,default=8)
    parser.add_argument("--ranks",type=int,nargs="+",default=(0,1,2,3))
    args=parser.parse_args()
    data=json.loads(args.input.read_bytes())
    report=regime_summary(data["events_by_arm"],data["transitions_by_arm"],
                          args.window,args.guard,args.ranks)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
