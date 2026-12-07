from copy import deepcopy

import pytest

from benchmarks.minimax_window_residency import summarize


BATCH = 32
LATE = (415, 96)
T8 = list(range(8))
OTHER8 = list(range(8, 16))


def state(ordinal, layers=(), *, filling=False):
    return dict(ordinal=ordinal, level=int(bool(layers)), offloaded_layers=list(layers),
                offloaded_units=len(layers), total_units=60, fill_pending=filling)


def receipts(commits=(), fills=()):
    row = dict(actual_batch=BATCH, decode_steps=512, full_graph_ordinals=list(range(1, 513)),
               transition_trace=dict(first_decode=state(1), committed=list(commits), complete_through=512),
               fill_changes=list(fills))
    return [deepcopy(row) | {"rank": rank} for rank in range(8)]


def test_commit_before_late_window_sets_constant_placement():
    result = summarize(receipts([state(415, T8)]), *LATE, BATCH)
    assert result["ordinals"] == [416, 511]
    assert result["rank_placement_agreement"] and result["unchanged_placement_no_fill"]
    assert not result["all_resident"]
    assert not result["lookahead_boundary_management_possible"]
    for row in result["ranks"]:
        assert row["states"] == [{"level": 1, "offloaded_layers": T8}]
        assert row["placement_constant"] and not row["committed_change_ordinals"]


def test_commit_at_first_measured_decode_is_in_window():
    result = summarize(receipts([state(416, T8)]), *LATE, BATCH)
    assert result["rank_placement_agreement"]
    assert not result["unchanged_placement_no_fill"]
    for row in result["ranks"]:
        assert row["placement_constant"] and row["committed_change_ordinals"] == [416]


def test_pending_fill_crossing_into_window_prevents_unchanged():
    fills = [dict(ordinal=415, fill_pending=True), dict(ordinal=418, fill_pending=False)]
    result = summarize(receipts(fills=fills), *LATE, BATCH)
    assert result["rank_placement_agreement"] and result["all_resident"]
    assert not result["unchanged_placement_no_fill"]
    assert result["ranks"][0]["fill_pending_ordinals"] == [416, 417]


def test_d512_lookahead_does_not_change_late_window():
    fills = [dict(ordinal=512, fill_pending=True)]
    result = summarize(receipts([state(512, T8, filling=True)], fills), *LATE, BATCH)
    assert result["rank_placement_agreement"] and result["unchanged_placement_no_fill"]
    assert result["all_resident"]
    assert result["lookahead_boundary_management_possible"]
    for row in result["ranks"]:
        assert row["states"] == [{"level": 0, "offloaded_layers": []}]
        assert not row["committed_change_ordinals"] and not row["fill_pending_ordinals"]


def test_rank7_different_layer_set_at_same_level_breaks_agreement():
    rows = receipts([state(415, T8)])
    rows[7]["transition_trace"]["committed"] = [state(415, OTHER8)]
    result = summarize(rows, *LATE, BATCH)
    assert not result["rank_placement_agreement"]
    assert not result["unchanged_placement_no_fill"]
    assert all(row["placement_constant"] for row in result["ranks"])


@pytest.mark.parametrize("missing", ["ordinal", "count", "transition"])
def test_rejects_incomplete_512_step_coverage(missing):
    rows = receipts()
    if missing == "ordinal":
        rows[7]["full_graph_ordinals"].pop()
    elif missing == "count":
        rows[7]["decode_steps"] = 511
    else:
        rows[7]["transition_trace"]["complete_through"] = 511
    with pytest.raises(ValueError, match="incomplete rank/batch/Graph residency coverage"):
        summarize(rows, *LATE, BATCH)


def test_legacy_window_uses_same_inclusive_commit_semantics():
    result = summarize(receipts([state(33, T8), state(289, OTHER8)]), 32, 256, BATCH)
    assert result["ordinals"] == [33, 288]
    assert result["rank_placement_agreement"] and not result["unchanged_placement_no_fill"]
    assert result["ranks"][0]["committed_change_ordinals"] == [33]
    assert result["ranks"][0]["states"] == [{"level": 1, "offloaded_layers": T8}]
