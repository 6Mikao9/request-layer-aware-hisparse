import json

import pytest

from benchmarks.analyze_minimax_arrival_controller import main, summarize


def test_half_open_window_and_rank_zero_guard_diagnostic():
    decision = dict(rank=0, event="arrival_controller_probe", time_ns=10, reason="hold",
                    busy=False, pressure=True, waiting=20, running=31, level=0, step_ms=40.1,
                    base_intercept_ms=0, base_slope_ms_per_request=1.3,
                    guard_input=[1, 40, 100, 120], guard_output=[0, 32, 90, 100],
                    scheduler_snapshot={"queue_counts": {"preallocation": 19, "transfer": 1}},
                    evaluated_operating_points=[dict(level=1, batch=40, predicted_tokens_per_s=600)],
                    private_rid="must-not-export")
    tick = dict(rank=0, event="arrival_runtime_tick_probe", time_ns=11,
                before=dict(level=0, last_is_decode=True, last_request_count=32), step_ms_added_count=1)
    sample = dict(rank=0, event="sample", time_ns=15, server_queued=21)
    other = dict(decision, time_ns=19, busy=True, pressure=False, base_intercept_ms=None,
                 guard_input=None, guard_output=None)
    rows = [dict(decision, time_ns=9), decision, tick, sample, other, dict(decision, time_ns=20)]
    report = summarize(rows, 10, 20)
    assert report["decision_count"] == 2 and report["tick_count"] == 1
    assert report["busy_decisions"] == 1 and report["pressure_decisions"] == 1
    assert report["guard_requested_higher_selected_t0"] == 1
    assert report["zero_intercept_fraction"] == 1 and report["intercept_available_decisions"] == 1
    assert report["raw_decode_steps_by_pre_tick_level_and_last_batch"] == {"level0/B32": 1}
    assert report["fit_observations_by_current_level_and_running_batch"] == {"level0/B31": 2}
    assert report["deduplicated_queue_components"]["preallocation"]["median"] == 19
    assert report["scheduler_queued"]["median"] == 21
    assert report["representative_decision"]["time_ns"] == 10
    assert report["predicted_candidate_tokens_per_s_by_level_and_batch"]["level1/B40"]["median"] == 600
    assert "must-not-export" not in json.dumps(report)
    with pytest.raises(ValueError, match="rank-zero"):
        summarize([dict(sample, rank=1)], 10, 20)


def test_cli_empty_window_is_explicit(monkeypatch, tmp_path, capsys):
    events = tmp_path / "arrival-rank-0.jsonl"
    events.write_text('{"time_ns": 9, "rank": 0, "event": "other"}\n{"time_ns":')
    monkeypatch.setattr("sys.argv", ["controller", str(events), "--start-ns", "10", "--end-ns", "20"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["tick_count"] == report["decision_count"] == 0
    assert report["zero_intercept_fraction"] is None and report["representative_decision"] is None
