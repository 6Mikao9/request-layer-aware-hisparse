from copy import deepcopy

import pytest

from benchmarks.minimax_residency_boundary import classify, summarize


def state(ordinal, offloaded=0):
    return dict(ordinal=ordinal, offloaded_units=offloaded, total_units=60)


def trial(batch, *, mixed=None):
    row = dict(import_readbacks=batch, import_state=state(0), decode_steps=512,
               actual_batch=batch, full_graph_ordinals=list(range(33, 289)),
               transition_trace=dict(first_decode=state(1), complete_through=512,
                                     committed=[] if mixed is None else [state(mixed, 8)]))
    return dict(arm="D", tp=4, batch=batch, status="completed", series_sha256="a"*64,
                input_sha256=[f"{i:064x}" for i in range(batch)],
                ranks=[dict(deepcopy(row), rank=rank) for rank in range(4)])


def test_reports_adjacent_qualified_residency_boundary():
    result = summarize([trial(10, mixed=120), trial(8), trial(9)])
    assert result["boundary"] == dict(previous_all_resident_B=9, first_mixed_B=10,
                                      first_mixed_ordinal=120, ranks_first_mixed=[0, 1, 2, 3],
                                      highest_offload_rank_at_first_mixed=0)
    assert result["trials"][-1]["first_decode"] == "all-resident"
    assert result["trials"][-1]["steady_states"] == ["all-resident", "mixed"]


def test_per_step_evidence_catches_transient_mix_despite_resident_endpoints():
    item = trial(10)
    for rank in item["ranks"]:
        del rank["transition_trace"]
        rank["step_states"] = [state(i, 8 if i == 200 else 0) for i in range(1, 513)]
    assert classify(item)["first_mixed_ordinal"] == 200
    item["ranks"][3]["step_states"][199] = state(200, 16)
    assert classify(item)["placement"] == "unknown"


@pytest.mark.parametrize("missing", ["first", "coverage", "graph", "rank", "import"])
def test_missing_evidence_is_unknown(missing):
    item = trial(9, mixed=32)
    rank = item["ranks"][3]
    if missing == "first":
        del rank["transition_trace"]["first_decode"]
    elif missing == "coverage":
        rank["transition_trace"]["complete_through"] = 288
    elif missing == "graph":
        rank["full_graph_ordinals"].remove(200)
    elif missing == "rank":
        item["ranks"].pop()
    else:
        del rank["import_state"]
    assert classify(item)["placement"] == "unknown"
    report = summarize([trial(8), item, trial(10), trial(11, mixed=40)])
    assert report["boundary"]["previous_all_resident_B"] == 10
    assert 9 not in report["observed_B"]


def test_requires_adjacent_batch_nested_inputs_and_identical_settings():
    assert summarize([trial(8), trial(10, mixed=120)])["boundary"] is None
    failed = dict(trial(9), status="admission-failed")
    report = summarize([trial(8), failed, trial(10, mixed=120)])
    assert report["boundary"] is None
    assert report["brackets"] == [dict(resident_B=8, mixed_B=10, adjacent=False, interior_attempted_B=[9])]
    assert report["observed_B"] == [8, 10]
    different = dict(trial(9), series_sha256="b"*64)
    with pytest.raises(ValueError, match="search settings"):
        summarize([trial(8), different])
    different = trial(9)
    different["input_sha256"][0] = "b"*64
    with pytest.raises(ValueError, match="nested batch prefixes"):
        summarize([trial(8), different])


def test_nonresident_import_only_is_not_a_qualified_resident_neighbor():
    item = trial(8)
    for rank in item["ranks"]:
        rank["import_state"] = state(0, 8)
    assert classify(item)["placement"] == "nonresident-import-only"
    assert summarize([item, trial(9, mixed=120)])["boundary"] is None


@pytest.mark.parametrize("offloaded", [8, 60])
def test_c_uses_system_residency_when_only_one_rank_offloads(offloaded):
    item = dict(trial(9), arm="C")
    item["ranks"][2]["transition_trace"]["committed"].append(state(66, offloaded))
    item["ranks"][3]["transition_trace"]["committed"].append(state(81, 15))
    result = classify(item)
    assert result["placement"] == "mixed"
    assert result["first_mixed_ordinal"] == 66
    assert result["ranks_first_mixed"] == [2]
    assert result["highest_offload_rank_at_first_mixed"] == 2
    assert "no inference for untested B" in summarize([dict(trial(8), arm="C"), item])["boundary_scope"]


def test_coarse_and_binary_observations_find_exact_adjacent_bracket():
    trials = [trial(8), trial(16), trial(24, mixed=24), trial(20, mixed=60),
              trial(18), trial(19, mixed=120)]
    coarse = summarize(trials[:3])
    assert coarse["boundary"] is None
    assert coarse["brackets"] == [dict(resident_B=16, mixed_B=24, adjacent=False, interior_attempted_B=[])]
    refined = summarize(trials)
    assert refined["observed_B"] == [8, 16, 18, 19, 20, 24]
    assert refined["boundary"]["previous_all_resident_B"] == 18
    assert refined["boundary"]["first_mixed_B"] == 19
    assert refined["first_observed_mixed_B"] == 19
    assert not refined["nonmonotonic_observed"]


def test_marks_later_resident_observation_above_a_mixed_batch():
    report = summarize([trial(8), trial(16, mixed=20), trial(18), trial(19, mixed=100)])
    assert report["first_observed_mixed_B"] == 16
    assert report["boundary"]["first_mixed_B"] == 19
    assert report["nonmonotonic_observed"]
    assert report["resident_B_above_first_mixed"] == [18]
    assert [(row["resident_B"], row["mixed_B"]) for row in report["brackets"]] == [(8, 16), (18, 19)]
