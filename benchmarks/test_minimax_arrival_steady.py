import json
import math

import pytest

from benchmarks.minimax_arrival_steady import NS, SCHEMA, _plot_series, _reject_profiled, summarize


def test_clean_curve_preserves_gaps_and_draws_only_verified_overload_separately():
    planned = [1, 1.25, 1.5, 1.75, 2]
    for arm in ("A", "D", "R"):
        stable = {"stable": True, "steady_tokens_s": 512}
        rows = {(arm, 1): dict(stable, target_rps=1), (arm, 2): dict(stable, target_rps=2),
                (arm, 1.5): dict(stable=False, target_rps=1.5, observed_tokens_s=400,
                                 throughput_status="verified_overload"),
                (arm, 1.75): dict(stable=False, target_rps=1.75, observed_tokens_s=500,
                                  reasons=["overload_queue_growth", "failed_requests"],
                                  flow_balance={"arrivals_minus_completions": 3})}
        xs, ys, overload = _plot_series(rows, arm, planned, "target_rps")
        assert xs[0] == 1 and xs[-1] == 2 and ys[0] == ys[-1] == 512
        assert all(math.isnan(value) for value in xs[1:-1] + ys[1:-1])
        assert overload == [(1.5, 400)]


def test_clean_plot_rejects_profile_labels_and_raw_trace_in_profiled_directory(tmp_path):
    with pytest.raises(ValueError, match="profiled"):
        _reject_profiled({"preparation": {"profiled": True}})
    point = tmp_path / "point-00"
    point.mkdir()
    (tmp_path / "arrival-plan.json").write_text(json.dumps({"profiled": True}))
    with pytest.raises(ValueError, match="profiled"):
        _reject_profiled({}, point / "private-trace.json")
    (tmp_path / "arrival-plan.json").write_text(json.dumps({"profiled": False}))
    _reject_profiled({}, point / "private-trace.json")


def test_history_only_point_stays_a_gap_even_with_stable_throughput(tmp_path):
    stable = dict(arm="A", target_rps=1.5, stable=True, steady_tokens_s=500)
    rows = {("A", 1.5): dict(stable, history_only=True)}
    xs, ys, overload = _plot_series(rows, "A", [1.5], "target_rps")
    assert math.isnan(xs[0]) and math.isnan(ys[0])
    assert not overload
    point = tmp_path / "point-00"
    point.mkdir()
    (tmp_path / "arrival-plan.json").write_text(json.dumps(
        {"series": "A", "history_only_rates": [1.5]}))
    assert _reject_profiled(stable, point / "private-trace.json")


def trace():
    requests = [
        dict(scheduled_ns=i * NS, sent_ns=i * NS, received_ns=i * NS, completed_ns=(i + 1) * NS,
             successful=True, events=[[(i + 1) * NS, 10]])
        for i in range(9)
    ]
    samples = [
        dict(time_ns=i * NS // 2, server_queued=0, active=1, client_pending=0)
        for i in range(19)
    ]
    return dict(schema=SCHEMA, arm="D", target_rps=1, decode_only=True,
                boundary_tokens_excluded=True,
                offer=dict(start_ns=0, end_ns=9 * NS), requests=requests, samples=samples)


def report(value):
    return summarize(value, warmup_ns=2 * NS, window_ns=6 * NS, bins=3)


def test_half_open_token_deltas_and_coalesced_events():
    value = trace()
    # A request can contribute tokens despite completing during drain.
    value["requests"][1].update(completed_ns=9 * NS,
                                events=[[2 * NS - 1, 3], [2 * NS, 13], [8 * NS, 99]])
    # Preserve flow balance by completing an earlier pre-window request inside.
    value["requests"][0]["completed_ns"] = 2 * NS
    row = report(value)
    assert row["stable"]
    assert row["bin_counts"]["tokens"] == [20, 20, 20]
    assert row["coalesced_intervals"] == 6
    assert row["steady_tokens_s"] == 10
    assert row["boundary_coalesced_intervals"] == 3
    assert row["client_dispatch_rps"] == row["server_received_rps"] == 1


def test_under_delivery_and_queue_growth_are_not_steady():
    value = trace()
    for i in (3, 5):
        value["requests"][i].update(sent_ns=None, received_ns=None, completed_ns=None,
                                    successful=False, events=[])
    for i, sample in enumerate(value["samples"]):
        sample["server_queued"] = i
    row = report(value)
    assert not row["stable"]
    assert row["scheduled_rps"] == 1
    assert row["client_dispatch_rps"] == pytest.approx(4 / 6)
    assert {"client_under_delivery", "overload_queue_growth"} <= set(row["reasons"])
    assert row["steady_tokens_s"] is None


def test_modern_cadence_rejects_late_dispatched_catchup_with_same_window_total():
    value = trace() | {"http_workers": 1024}
    assert report(value)["stable"]
    value["requests"][2].update(sent_ns=4 * NS, received_ns=4 * NS,
                                completed_ns=5 * NS, events=[[5 * NS, 10]])
    row = report(value)
    assert row["client_dispatch_rps"] == row["scheduled_rps"]
    assert "client_dispatch_lag_exceeds_interval" in row["reasons"]
    assert row["arrival_cadence"]["dispatch_lag_max_ns"] == 2 * NS


def test_modern_cadence_distinguishes_native_intake_from_later_queueing():
    value = trace() | {"http_workers": 1024}
    # Move two native receipts into the next bin while dispatch stays on time.
    for i in (2, 3):
        value["requests"][i].update(received_ns=4 * NS, completed_ns=6 * NS, events=[[6 * NS, 10]])
    row = report(value)
    assert row["server_received_rps"] == row["scheduled_rps"]
    assert row["arrival_cadence"]["received_minus_scheduled_by_bin"] == [-2, 2, 0]
    assert row["arrival_cadence"]["dispatch_lag_p95_ns"] == 0
    assert "scheduler_receive_cadence_differs_from_plan" in row["reasons"]
    assert "client_dispatch_lag_exceeds_interval" not in row["reasons"]

    value = trace() | {"http_workers": 1024}
    for i, sample in enumerate(value["samples"]):
        sample["server_queued"] = i
    row = report(value)
    assert row["arrival_cadence"]["received_minus_scheduled_by_bin"] == [0, 0, 0]
    assert "scheduler_receive_cadence_differs_from_plan" not in row["reasons"]


def test_sampling_gap_and_bad_cumulative_counts():
    value = trace()
    assert report(value)["stable"]
    value["requests"][2]["received_ns"] = None
    assert report(value)["server_received_rps"] is None
    del value["samples"][8:12]
    assert "insufficient_queue_coverage" in report(value)["reasons"]
    value["requests"][2]["events"].append([3 * NS, 9])
    with pytest.raises(ValueError, match="chronology"):
        report(value)


@pytest.mark.parametrize(("outcome", "reason"), [
    (dict(failed_ns=5 * NS), "failed_requests"),
    ({}, "unfinished_requests"),
    (dict(sent_ns=None, received_ns=None, events=[]), "client_omitted_requests"),
])
def test_single_request_failure_cannot_be_absorbed_by_rate_tolerance(outcome, reason):
    value = trace()
    value["requests"][4].update(completed_ns=None, successful=False, **outcome)
    row = report(value)
    assert reason in row["reasons"]
    assert row["steady_tokens_s"] is None


def test_explicit_measured_phase_and_missing_trace_receipt():
    value = trace()
    value["measured"] = dict(start_ns=2 * NS, end_ns=8 * NS)
    value["planned_requests"] = len(value["requests"]) + 1
    assert "client_trace_omits_planned_requests" in report(value)["reasons"]
    with pytest.raises(ValueError, match="measured offer phase"):
        summarize(value, warmup_ns=NS, window_ns=6 * NS, bins=3)
    value["server_receive_boundary"] = "scheduler"
    value["requests"][4]["received_ns"] = None
    assert "missing_server_receive_receipts" in report(value)["reasons"]


def _two_req_s(queues, *, service_drift):
    value = trace()
    value.update(target_rps=2, offer=dict(start_ns=0, end_ns=200 * NS))
    value["requests"] = []
    for i in range(400):
        sent = i * NS // 2
        service_delay = int(sent * 8 / 240) if service_drift else 0
        done = sent + NS // 4 + service_delay
        value["requests"].append(dict(
            scheduled_ns=sent, sent_ns=sent, received_ns=sent, completed_ns=done,
            successful=True, events=[[sent + NS // 8, 8], [done, 10]],
        ))
    value["samples"] = [
        dict(time_ns=i * NS, active=6, client_pending=0,
             server_queued=queues[min(5, max(0, (i - 20) // 20))])
        for i in range(201)
    ]
    return summarize(value, warmup_ns=20 * NS, window_ns=120 * NS)


def test_small_persistent_overload_leaks_below_old_percentage_bounds():
    result = _two_req_s([0, 2, 3, 5, 6, 8], service_drift=True)
    assert result["flow_balance"]["arrivals_minus_completions"] == 8
    assert result["flow_balance"]["queued_last_minus_first_third_mean"] == 6
    assert result["reasons"] == ["overload_queue_growth"]
    assert result["observed_tokens_s"] > 0
    assert result["steady_tokens_s"] is None


def test_balanced_flow_with_small_queue_jitter_remains_steady():
    result = _two_req_s([4, 5, 4, 6, 3, 4], service_drift=False)
    assert result["flow_balance"]["arrivals_minus_completions"] == 0
    assert result["reasons"] == []
    assert result["steady_tokens_s"] == 20
