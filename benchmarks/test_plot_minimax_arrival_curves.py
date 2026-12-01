import json
from pathlib import Path

import pytest

from benchmarks import plot_minimax_arrival_curves as curves


def fixture(monkeypatch):
    common = dict(source_bank_sha256="a"*64, capsule_sha256="b"*64, wave_identity="c"*64,
                  fixed_kv_budget_bytes=100, graph_buckets=[8], warmup_s=60,
                  measured_s=120, drain_s=180, pin_arrival_staging=False,
                  pinned_source_bank_bytes_per_rank=0, contiguous_arrival_copy=False,
                  receiver_pins={"decode.py": "d"*64}, max_running_requests=64,
                  cmd=["--model-path", "/private/model", "--tp-size", "8"])
    prep = {arm: dict(common, series=arm, rates=[1.5]) for arm in curves.ARMS}
    stable = dict(target_rps=1.5, reasons=[], stable=True,
                  steady_tokens_s=768.0, observed_tokens_s=768.0)
    points = {arm: dict(stable, arm=arm) for arm in curves.ARMS}
    points["D"].update(stable=False, steady_tokens_s=None, observed_tokens_s=466.0,
                       reasons=["overload_queue_growth"], flow_balance={"arrivals_minus_completions": 69})
    hashes = {"preparation": "d-prep", "point_plan": "d-plan",
              "private_trace": "d-trace", "drain_receipt": "d-drain"}
    history = dict(target_reference=dict(schema=curves.SCHEMA, eligible_rates=[1.5],
                   evidence_sha256=dict(hashes),
                   point=dict(control_eligible=True, mechanism_verified=True, measurement_verified=True,
                              drain_verified=True, qualification_verified=True,
                              throughput_status="verified_overload",
                              target_rps=1.5, steady_tokens_s=None, observed_tokens_s=466.0)))
    masks = {"A": [], "D": [0, 1], "R": [2, 3]}

    monkeypatch.setattr(curves, "_record", lambda root: (prep[root.name], {"points": [points[root.name]]}))
    monkeypatch.setattr(curves, "_history", lambda *args: history)
    monkeypatch.setattr(curves, "_verify_source_history", lambda *args: None)
    monkeypatch.setattr(curves, "_policy", lambda root, *_: dict(
        pair_sha="automatic" if root.name == "D" else "random",
        source_pair_sha="automatic", shared_config={"controller": {"interval_steps": 8}}, resources={},
    ))
    monkeypatch.setattr(curves, "_point", lambda root, *_: (
        dict(offloaded_layer_lists_by_rank=[masks[root.name]] * 8, stable_layer_state=True,
             active_mixed_fraction=1.0 if root.name != "A" else 0), True, hashes))
    return prep, points, history, masks


def test_keeps_overload_and_missing_outside_stable_series(monkeypatch):
    fixture(monkeypatch)
    report = curves.aggregate([Path("D"), Path("A")], rates=[2.0])
    status = {(p["arm"], p["target_rps"]): (p["status"], p["steady_tokens_s"]) for p in report["points"]}
    assert status == {("A", 1.5): ("steady", 768.0), ("D", 1.5): ("overload", None),
                      ("R", 1.5): ("missing", None), ("A", 2.0): ("missing", None),
                      ("D", 2.0): ("missing", None), ("R", 2.0): ("missing", None)}
    assert "model_path" not in report["identity"]


def test_rejects_cross_run_and_resource_mismatches(monkeypatch):
    prep, _, history, _ = fixture(monkeypatch)
    prep["A"]["fixed_kv_budget_bytes"] += 1
    with pytest.raises(ValueError, match="control identity"):
        curves.aggregate([Path("D"), Path("A")])
    prep["A"]["fixed_kv_budget_bytes"] -= 1
    history["target_reference"]["evidence_sha256"]["private_trace"] = "another-run"
    with pytest.raises(ValueError, match="history target"):
        curves.aggregate([Path("D"), Path("A")])


def test_random_keeps_steady_different_counts_and_marks_no_selection_contrast(monkeypatch):
    _, _, _, masks = fixture(monkeypatch)
    masks["R"] = masks["D"][:]
    point = curves.aggregate([Path("D"), Path("A"), Path("R")])["points"][2]
    assert point["status"] == "steady"
    assert point["annotations"] == ["no_selection_contrast"]
    masks["R"] = [3, 4, 5]
    point = curves.aggregate([Path("D"), Path("A"), Path("R")])["points"][2]
    assert point["status"] == "steady"
    assert point["realized_offloaded_layers"] == 3
    assert point["annotations"] == ["different_realized_offload_counts"]


def test_incomplete_run_only_preserves_points_before_failed_index(tmp_path):
    (tmp_path / "arrival-plan.json").write_text(json.dumps(dict(
        schema="minimax-arrival-preparation-v1", series="D", rates=[1.5, 2.0, 2.5])))
    (tmp_path / "arrival-incomplete.json").write_text(json.dumps(dict(
        stopped_after=1, points=[dict(target_rps=1.5), dict(target_rps=2.0)], history_points=[])))
    _, record = curves._record(tmp_path)
    assert record["failed_rate"] == 2.0
    assert record["points"] == [dict(target_rps=1.5)]


def test_random_policy_must_derive_from_exact_automatic_pair(monkeypatch):
    fixture(monkeypatch)
    native = curves._policy

    def altered_policy(root, *args):
        pair = native(root, *args)
        return dict(pair, source_pair_sha="foreign-d") if root.name == "R" else pair

    monkeypatch.setattr(curves, "_policy", altered_policy)
    with pytest.raises(ValueError, match="random policy must derive"):
        curves.aggregate([Path("D"), Path("R")])


def test_profile_marker_cannot_be_used_as_clean():
    with pytest.raises(ValueError, match="profiled"):
        curves._clean({"profiled": True})


def test_independent_resident_report_cannot_join_paired_curves(monkeypatch):
    prep, rows, _, _ = fixture(monkeypatch)
    scope = dict(comparison_scope=curves.INDEPENDENT_RESIDENT_SCOPE, selection_contrast=False)
    prep["A"].update(scope)
    rows["A"].update(scope)
    monkeypatch.setattr(curves, "_resident_budget", lambda *_: None)
    monkeypatch.setattr(curves, "_resident_qualification", lambda *_: None)
    report = curves.aggregate([Path("A")], rates=[2.0])
    assert report["comparison_scope"] == scope["comparison_scope"]
    assert report["selection_contrast"] is False
    assert [(row["arm"], row["status"]) for row in report["points"]] == [("A", "steady"), ("A", "missing")]
    with pytest.raises(ValueError, match="cannot share"):
        curves.aggregate([Path("A"), Path("D")])
    from benchmarks.minimax_arrival_steady import _reject_profiled

    with pytest.raises(ValueError, match="independent chart"):
        _reject_profiled({"preparation": prep["A"]})
    rows["A"]["selection_contrast"] = True
    with pytest.raises(ValueError, match="attribution"):
        curves.aggregate([Path("A")])


def test_independent_a_native_intake_and_empty_must_match_original_log():
    trace = dict(requests=[dict(transport_rid="private", scheduled_ns=10, sent_ns=11,
                                received_ns=12, completed_ns=21, successful=True, events=[[20, 512]])],
                 effective_drain_deadline_ns=30, effective_offer_end_ns=15, drained=True,
                 server_receive_boundary="native_scheduler_received_on_same_host_monotonic_clock",
                 samples=[dict(time_ns=22, active=0, server_queued=0, client_pending=0)])
    events = [dict(event="received", time_ns=12, rid="private"),
              dict(event="sample", time_ns=22, active=0, server_queued=0)]
    curves._intake_and_empty(trace, events, before=23, drain={"last_completion_ns": 21})
    with pytest.raises(ValueError, match="server-empty"):
        curves._intake_and_empty(trace, events, before=22)
    trace["samples"][0]["active"] = 1
    with pytest.raises(ValueError, match="queue samples"):
        curves._intake_and_empty(trace, events, before=23)
    trace["requests"][0]["received_ns"] = 13
    with pytest.raises(ValueError, match="scheduler intake"):
        curves._intake_and_empty(trace, events, before=23)


def test_independent_a_requires_all_rank_qualification_evidence(tmp_path, monkeypatch):
    identity = {"wave_identity": "wave", "capsule_sha256": "capsule", "source_bank_sha256": "bank"}
    arrivals = [dict(transport_rid=f"q{i}", source_rid=f"s{i}", at_s=0) for i in range(16)]
    plan = dict(identity, tp_size=8, decode_tokens=512, arrivals=arrivals)
    prep = dict(identity, qualification={}, graph_buckets=[1, 2])
    trace = dict(arm="A", offer={"start_ns": 10}, http_workers=16,
                 requests=[dict(row, scheduled_ns=10) for row in arrivals])
    graph = [dict(rank=i, full_graph=True, native_overlap=True, actual_batches=[1, 2],
                  rows=[[1, 1, True, False, 4], [2, 2, True, False, 3]]) for i in range(8)]
    proof = dict(qualified=True, drained=True, successful=16, graph=graph)
    logs = {i: [dict(event="decode_histogram", time_ns=12, rows=row["rows"]),
                dict(event="qualified", time_ns=15, sources=16)] for i, row in enumerate(graph)}
    monkeypatch.setattr(curves, "_read", lambda path: proof if path.name == "qualification-proof.json" else trace)
    monkeypatch.setattr(curves, "_ref", lambda *_: plan)
    monkeypatch.setattr(curves, "_rank_events", lambda *_: logs)
    monkeypatch.setattr(curves, "_next_offer", lambda *_: 20)
    monkeypatch.setattr(curves, "_intake_and_empty", lambda *args, **kw: None)
    curves._resident_qualification(tmp_path, prep)
    logs[7].pop()
    with pytest.raises(ValueError, match="eight native rank logs"):
        curves._resident_qualification(tmp_path, prep)


@pytest.mark.parametrize("tampered_key", ["reasons", "graph_proof"])
@pytest.mark.parametrize("arm, independent", [("A", True), ("A", False), ("D", False), ("R", False)])
def test_formal_point_rejects_tampered_summary(tmp_path, monkeypatch, arm, independent, tampered_key):
    prep = dict(series=arm, rates=[2],
                source_bank_sha256="bank", warmup_s=1, measured_s=1, drain_s=1)
    if independent:
        prep["comparison_scope"] = curves.INDEPENDENT_RESIDENT_SCOPE
    row = dict(arm=arm, target_rps=2, source_bank_sha256="bank", stable=False,
               observed_tokens_s=500, server_received_rps=2,
               throughput_basis="client_observed_decode_token_delivery",
               reasons=["overload_queue_growth"], graph_proof=[{"rank": i, "graph": True} for i in range(8)])
    trace = dict(arm=arm, target_rps=2, precheck_skipped=False, drained=True,
                 planned_requests=1, requests=[dict(successful=True)],
                 offer=dict(start_ns=0, end_ns=2*curves.NS),
                 measured=dict(start_ns=curves.NS, end_ns=2*curves.NS),
                 effective_offer_end_ns=2*curves.NS, effective_drain_deadline_ns=3*curves.NS)
    drain = dict(complete=True, client_complete=True, server_empty=True,
                 expected_requests=1, successful_requests=1)
    artifacts = {"summary.json": row, "private-trace.json": trace, "drain-receipt.json": drain}
    monkeypatch.setattr(curves, "_read", lambda path: artifacts[path.name])
    monkeypatch.setattr(curves, "_verify_plan", lambda *_: "plan")
    monkeypatch.setattr(curves, "_rank_events", lambda *_: {0: []})
    monkeypatch.setattr(curves, "_intake_and_empty", lambda *args, **kwargs: None)
    monkeypatch.setattr(curves, "summarize", lambda *args, **kwargs: row)
    native = dict(row)
    native[tampered_key] = (["client_under_delivery"] if tampered_key == "reasons"
                            else [*row["graph_proof"][:7], {"rank": 7, "graph": False}])
    monkeypatch.setattr(curves, "formal_point", lambda *args, **kwargs: native)
    with pytest.raises(ValueError, match="recomputed formal point"):
        curves._point(tmp_path, prep, row)


def test_all_overload_figure_has_no_steady_line_or_legend(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    saved = []
    def capture(figure, path, **kwargs):
        ax, = figure.axes
        saved.append(path.suffix)
        assert not ax.lines
        assert ax.collections[0].get_offsets().shape == (3, 2)
        assert [row.get_text() for row in ax.get_legend().get_texts()] == ["Overload observation"]
        assert "0 steady points" in ax.get_title()
        assert "independent fully resident" in figure.get_suptitle()

    monkeypatch.setattr(Figure, "savefig", capture)
    plots = [dict(target_rps=rate, status="overload", observed_tokens_s=rate * 400,
                  steady_tokens_s=None) for rate in (1.25, 1.5, 1.75)]
    curves._plot_independent(plots, tmp_path / "synthetic")
    assert saved == [".png", ".pdf"]


@pytest.mark.parametrize("warmup_only", [False, True])
def test_history_validates_actual_control_prefix_and_detects_tampering(tmp_path, warmup_only):
    from benchmarks import minimax_arrival_history_evidence as history
    from benchmarks.test_minimax_arrival_history_evidence import record, save, skip_warmup

    prep, _, plans = record(tmp_path)
    points = tmp_path / "point-00"
    if warmup_only:
        skip_warmup(tmp_path, plans[0])
    reference = history.build(tmp_path, 2)
    save(tmp_path / "history-reference.json", reference)
    curves._verify_source_history(tmp_path, prep, reference)
    prep.update(series="A", history_sha256=reference["history_sha256"], history_only_rates=[1])
    trace_path = points / "private-trace.json"
    trace = json.loads(trace_path.read_bytes())
    trace["arm"] = "A"
    summary = dict(target_rps=1, history_only=True)
    if warmup_only:
        trace["precheck_receipt"]["reason"] = history.REPLAY_STOP
        expected = reference["prefix"][0]
        summary.update({key: expected[key] for key in ("kind", "offered_requests", "offered_prefix_sha256")})
    save(trace_path, trace)
    save(points / "history-summary.json", summary)
    completed = dict(history_points=[summary], points=[dict(target_rps=2)])
    assert curves._history(tmp_path, prep, completed, 2) == reference
    if warmup_only:
        save(trace_path, dict(trace, http_workers=42))
        with pytest.raises(ValueError, match="HTTP worker capacity differs"):
            curves._history(tmp_path, prep, completed, 2)
    trace["requests"][0]["sent_ns"] = None
    save(trace_path, trace)
    with pytest.raises(ValueError, match="warmup replay|full history"):
        curves._history(tmp_path, prep, completed, 2)


def test_multi_report_uses_each_predeclared_reference_and_refuses_missing_points(tmp_path, monkeypatch):
    references = [dict(point=dict(target_rps=rate), label=label)
                  for rate, label in ((1.5, "earlier"), (2, "terminal"))]
    history = dict(history_sha256="matched", report_rates=[1.5, 2], point_references=references,
                   target_reference=references[-1])
    prep = dict(rates=[1.5, 2], report_rates=[1.5, 2], history_only_rates=[],
                history_sha256="matched", qualification={}, plan_paths=[{}, {}])
    record = dict(points=[dict(target_rps=1.5), dict(target_rps=2)], history_points=[])
    monkeypatch.setattr(curves, "_ref", lambda *_: {})
    monkeypatch.setattr(curves, "validate_history", lambda *_: history)
    verified = curves._history(tmp_path, prep, record, 1.5)
    assert curves._reference_for_rate(verified, 1.5)["label"] == "earlier"
    assert curves._reference_for_rate(verified, 2)["label"] == "terminal"
    with pytest.raises(ValueError, match="bound workload history"):
        curves._history(tmp_path, prep, dict(record, points=record["points"][1:]), 2)
    partial = dict(record, points=record["points"][:1], failed_rate=2)
    assert curves._history(tmp_path, prep, partial, 1.5) == history
    with pytest.raises(ValueError, match="unique predeclared"):
        curves._reference_for_rate(dict(history, point_references=references[1:]), 1.5)
