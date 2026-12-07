from hashlib import sha256
import json

import pytest

from benchmarks import analyze_minimax_arrival_execution as execution


def hist(stamp, rows=None, *, rank=0):
    return dict(rank=rank, time_ns=stamp, event="decode_histogram",
                rows=[[31, 32, True, False, 1]] if rows is None else rows)


def test_strict_flush_boundaries_padding_and_step_weighting():
    events = [
        hist(90), hist(100, [[32, 32, True, False, 9]]),
        dict(rank=0, time_ns=100, event="sample", active=31, server_queued=17),
        hist(110, [[30, 32, True, False, 2], [32, 32, True, False, 1]]),
        hist(119, [[31, 32, True, True, 1], [32, None, False, False, 1]]),
        dict(rank=0, time_ns=119, event="sample", active=32, server_queued=19),
        hist(120, [[32, 32, True, False, 7]]), hist(130),
    ]
    report = execution.execution_window(events, 0, 100, 120, [32])
    assert report["included_flushes"] == 2
    assert report["measured_steps_covered_by_complete_flushes"] == 5
    assert report["step_weighted_actual_batch"] == 31
    assert report["full_graph_padding_fraction"] == 5 / 128
    assert report["full_graph_fraction"] == report["native_overlap_fraction"] == 0.8
    assert report["discarded_edges"]["left"] == {"flushes": 1, "steps": 9}
    assert report["discarded_edges"]["right"] == {"flushes": 1, "steps": 7}
    assert report["rank_zero_queue_samples"]["active_by_sample_count"] == {31: 1, 32: 1}
    assert report["last_included_flush_ns_relative"] == 19


def test_unknown_and_double_crossing_flushes_are_not_split():
    no_predecessor = execution.execution_window([hist(105), hist(115)], 0, 100, 120, [32])
    assert no_predecessor["measured_steps_covered_by_complete_flushes"] == 1
    assert no_predecessor["discarded_edges"]["unknown_start"] == {"flushes": 1, "steps": 1}
    assert no_predecessor["post_window_flush_seen"] is False
    crossing = execution.execution_window([hist(99), hist(121)], 0, 100, 120, [32])
    assert crossing["full_graph_padding_fraction"] is None
    assert crossing["discarded_edges"]["both"] == {"flushes": 1, "steps": 1}
    with pytest.raises(ValueError, match="invalid decode histogram"):
        execution.execution_window([hist(99), hist(101, [[33, 32, True, False, 1]])], 0, 100, 120, [32])
    with pytest.raises(ValueError, match="strictly increasing"):
        execution.execution_window([hist(99), hist(99)], 0, 100, 120, [32])


def test_cli_keeps_eight_rank_results_separate_and_checks_verified_hashes(monkeypatch, tmp_path, capsys):
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        return sha256(raw).hexdigest()

    prep_sha = save(tmp_path / "arrival-plan.json", dict(rates=[2], graph_buckets=[32]))
    digest = save(tmp_path / "point-00/private-trace.json",
                  dict(measured=dict(start_ns=100, end_ns=120), requests=["private-rid"]))
    log_dir = tmp_path / "arrival-events"
    log_dir.mkdir()
    for rank in range(8):
        rows = [dict(rank=rank, time_ns=95, event="received", rid="private-rid"),
                hist(100, rank=rank), hist(112, [[31, 32, True, False, rank + 1]], rank=rank),
                hist(120, rank=rank)]
        (log_dir / f"arrival-rank-{rank}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    rank_zero_sha = sha256((log_dir / "arrival-rank-0.jsonl").read_bytes()).hexdigest()
    checked = dict(
        comparison_scope="independent_resident_capacity", selection_contrast=False,
        preparation_sha256=prep_sha, rank_zero_events_sha256=rank_zero_sha,
        points=[dict(target_rps=2, independent_capacity_status="overload", evidence_sha256=dict(private_trace=digest))],
    )
    monkeypatch.setattr(execution, "verify_run", lambda *_a, **_kw: checked)
    execution.main(["--root", str(tmp_path), "--rate", "2"])
    raw = capsys.readouterr().out
    result = json.loads(raw)
    assert "private-rid" not in raw
    assert len(result["rank_events_sha256"]) == 8
    point, = result["points"]
    assert [row["measured_steps_covered_by_complete_flushes"] for row in point["ranks"]] == list(range(1, 9))
    save(tmp_path / "point-00/private-trace.json", dict(measured=dict(start_ns=99, end_ns=120)))
    with pytest.raises(ValueError, match="trace changed"):
        execution.analyze(tmp_path)
