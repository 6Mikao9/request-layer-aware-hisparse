import json

import pytest

from benchmarks.minimax_regime_summary import regime_summary


def client(step_ms, *, stall_ms=0):
    ns=round(step_ms*1_000_000)
    delay=round(stall_ms*1_000_000)
    return {"private-a":[[i,i*ns+(delay if i>=169 else 0)] for i in range(1,513)],
            "private-b":[[i,i*ns+1200+(delay if i>=169 else 0)] for i in range(1,513)]}


def transition(step, ranks=(0,1,2,3), reason="same-level growth"):
    return [dict(event="hisparse_elastic_transition", rank=rank, status="committed",
                 decision=dict(step=step, reason=reason, level=0), seconds=(rank+1)/1000)
            for rank in ranks]


def test_excludes_one_shared_guard_without_subtracting_rank_time():
    report=regime_summary(
        dict(A=client(10),D=client(12,stall_ms=128),E=client(14)),
        dict(D=transition(0)+transition(168)+transition(304),E=transition(168)),
    )
    assert report["excluded_d_ordinal_ranges"]==[[161,176]]
    assert report["remaining_d_ordinal_ranges"]==[[33,160],[177,288]]
    for arm,step in (("A",10),("D",12),("E",14)):
        runs=report["arms"][arm]
        spans=runs["guard_excluded_windows"]
        assert [(row["start_frontier_d_ordinal"],row["end_frontier_d_ordinal"])
                for row in spans]==[(32,160),(176,288)]
        assert runs["pooled_guard_excluded_windows"]["steps"]==240
        assert runs["pooled_guard_excluded_windows"]["mean_wave_tpot_ms"]==pytest.approx(step)
        assert spans[0]["cadence"]["observed_request_intervals"]==256
    d=report["arms"]["D"]
    assert d["full_window_including_management"]["mean_wave_tpot_ms"]==pytest.approx(12.5)
    first,second=d["management_events"]
    assert first["effective_d_ordinal"]==169 and second["effective_d_ordinal"]==305
    assert second["excluded_d_ordinals"] is None
    assert first["rank_evidence_complete"] and first["max_rank_seconds"]==.004
    assert first["rank_seconds"]=={"0":.001,"1":.002,"2":.003,"3":.004}
    public=json.dumps(report)
    assert "private-" not in public and "frontier_ns" not in public


def test_union_merges_adjacent_guards_and_clips_steps_not_frontiers():
    report=regime_summary(
        dict(D=client(10),E=client(12)),
        dict(D=transition(28)+transition(79),E=transition(95)+transition(292)),
    )
    assert report["excluded_d_ordinal_ranges"]==[[33,36],[72,103],[285,288]]
    assert report["remaining_d_ordinal_ranges"]==[[37,71],[104,284]]
    assert report["arms"]["E"]["guard_excluded_windows"][0]["start_frontier_d_ordinal"]==36
    assert report["arms"]["E"]["guard_excluded_windows"][-1]["end_frontier_d_ordinal"]==284


def test_reports_missing_ranks_distinct_occurrences_and_keeps_their_guard():
    rows=transition(168,(0,1,3))+transition(168,(0,),reason="different event")
    report=regime_summary(dict(D=client(8)),dict(D=rows))
    assert report["excluded_d_ordinal_ranges"]==[[161,176]]
    first,second=report["arms"]["D"]["management_events"]
    assert first["missing_ranks"]==[2] and not first["rank_evidence_complete"]
    assert first["max_rank_seconds"] is None and first["max_observed_rank_seconds"]==.004
    assert second["occurrence"]==2 and second["missing_ranks"]==[1,2,3]
