import json

import pytest

from benchmarks.pd_client_cadence import paired_clean_windows, summarize, summarize_fixed_window


def test_fixed_window_uses_latest_of_four_arrivals_for_exact_ordinal_window():
    ms = 1_000_000
    trace = {
        request: [(d, ms * (d + request + d // 8)) for d in range(1, 161)]
        for request in range(4)
    }
    result = summarize_fixed_window(trace, batch=4, warm=32, steps=96)
    assert result["frontier_ns"][0] == 39 * ms
    assert result["frontier_ns"][-1] == 147 * ms
    assert result["nominal_progress_tokens"] == 384
    assert result["whole_window_tokens_s"] == pytest.approx(384 / 0.108)
    assert result["wave_tpot_p50_ms"] == 1
    assert result["wave_tpot_p95_ms"] == 2


@pytest.mark.parametrize(("events", "message"), [
    ([(2, 2), (3, 3), (4, 4)], "individually timed"),
    ([(1, 1), (2, 2), (4, 4)], "individually timed"),
    ([(1, 1), (2, 2), (3, 2), (4, 4)], "same timestamp"),
    ([(1, 1), (2, 2.5), (3, 3), (4, 4)], "integer client nanoseconds"),
    ([(1, 1), (2, 2), (3, 3)], "incomplete client measurement"),
])
def test_fixed_window_rejects_unresolved_arrivals(events, message):
    with pytest.raises(ValueError, match=message):
        summarize_fixed_window({0: events}, batch=1, warm=2, steps=2)


def test_fixed_window_rejects_a_partial_cohort():
    with pytest.raises(ValueError, match="declared batch"):
        summarize_fixed_window({0: [(1, 1), (2, 2)]}, batch=4, warm=1, steps=1)


def test_paired_clean_windows_suppress_keys_and_absolute_times():
    sglang = {
        "private-rid-one": [(1, 1000000000), (2, 1001000000), (3, 1002000000)],
        "private-rid-two": [(1, 1000500000), (2, 1001500000), (3, 1002500000)],
    }
    vllm = {
        "0": [(1, 4000000000), (2, 4002000000), (3, 4004000000)],
        "1": [(1, 4000500000), (2, 4002500000), (3, 4004500000)],
    }
    result = paired_clean_windows(sglang, vllm, batch=2, warm=1, steps=2)
    assert result["sglang"]["whole_window_wave_tpot_ms"] == 1
    assert result["sglang"]["whole_window_tokens_s"] == 2000
    assert result["vllm"]["whole_window_wave_tpot_ms"] == 2
    assert result["vllm"]["whole_window_tokens_s"] == 1000
    assert result["vllm"]["nominal_progress_tokens"] == 4
    assert result["vllm"]["whole_window_metric_kind"] == "nominal_cohort_progress"
    assert result["vllm"]["actual_window_received_tokens_s"] == 1000
    serialized = json.dumps(result)
    assert "private-rid" not in serialized
    assert "frontier_ns" not in serialized
    assert "4000000000" not in serialized


def test_paired_clean_windows_never_impute_missing_intervals():
    unmerged = {"rid": [(1, 0), (2, 1000000), (3, 2000000)]}
    merged = {"0": [(1, 0), (3, 2000000)]}
    result = paired_clean_windows(unmerged, merged, batch=1, warm=1, steps=2)
    assert result["vllm"]["whole_window_wave_tpot_ms"] == 1
    assert result["vllm"]["expected_request_intervals"] == 2
    assert result["vllm"]["observed_request_intervals"] == 0
    assert result["vllm"]["wave_tpot_p95_ms"] is None
    assert result["vllm"]["actual_window_received_tokens"] == 2
    with pytest.raises(ValueError, match="declared batch"):
        paired_clean_windows(unmerged, merged, batch=2, warm=1, steps=2)


def test_received_progress_counts_complete_chunks_by_common_host_time():
    ms = 1_000_000
    report = summarize({
        "early": [(1, ms), (2, 2 * ms), (3, 3 * ms), (4, 4 * ms),
                  (5, 5 * ms), (7, 8 * ms), (8, 11 * ms), (9, 12 * ms)],
        "late": [(2, 5 * ms), (3, 9 * ms), (4, 11 * ms)],
    }, warm=2, steps=2)
    # (5ms, 11ms] excludes both start-timestamp chunks and includes tokens
    # beyond D4 from the early request, including its whole coalesced chunk.
    assert report["whole_window_seconds"] == 0.006
    assert report["nominal_progress_tokens"] == 4
    assert report["actual_window_received_tokens"] == 5
    assert report["whole_window_tokens_s"] == pytest.approx(4 / 0.006)
    assert report["actual_window_received_tokens_s"] == pytest.approx(5 / 0.006)


def test_partial_and_output_free_spill_wait_remains_in_wall_time():
    ms = 1_000_000
    uninterrupted = {i: [(d, d * ms) for d in range(1, 289)] for i in range(16)}
    partial = {
        i: [(d, ts + (400 * ms if d > 248 or (d == 248 and i >= 2) else 0))
            for d, ts in events]
        for i, events in uninterrupted.items()
    }
    before = summarize(uninterrupted, warm=32, steps=256)
    report = summarize(partial, warm=32, steps=256)
    assert report["whole_window_seconds"] == pytest.approx(before["whole_window_seconds"] + 0.4)
    assert report["actual_window_received_tokens"] == report["nominal_progress_tokens"] == 4096
    assert report["actual_window_received_tokens_s"] < before["actual_window_received_tokens_s"]


@pytest.mark.parametrize("events", [
    [(1, 1), (3, 3), (4, 4)],  # D2 hidden in a chunk ending at D3
    [(2, 2), (3, 3), (5, 5)],  # D4 hidden in a chunk ending at D5
])
def test_received_rate_is_unavailable_if_either_ordinal_endpoint_is_hidden(events):
    report = summarize({0: events}, warm=2, steps=2)
    assert report["nominal_progress_tokens"] == 2
    assert report["whole_window_seconds"] is None
    assert report["whole_window_tokens_s"] is None
    assert report["actual_window_received_tokens"] is None
    assert report["actual_window_received_tokens_s"] is None
