from copy import deepcopy
from hashlib import sha256
import json

import pytest

from benchmarks import analyze_minimax_arrival_output_flatness as flatness
from benchmarks.analyze_minimax_arrival_output_flatness import analyze, main, NS, output_flatness
from benchmarks.minimax_arrival_steady import summarize


def uniform_trace():
    start, end = 60 * NS, 180 * NS
    rows = []
    for i in range(180):
        scheduled = i * NS
        # Each synthetic request crosses into its next one-second slot.
        done = scheduled + NS
        rows.append(dict(transport_rid=f"private-{i}", source_rid=f"source-{i % 16}",
                         scheduled_ns=scheduled, sent_ns=scheduled, received_ns=scheduled,
                         completed_ns=done, successful=True, events=[[done, 512]]))
    return dict(
        schema="minimax-arrival-trace-v1", arm="A", target_rps=1, offer=dict(start_ns=0, end_ns=end),
        measured=dict(start_ns=start, end_ns=end), planned_requests=len(rows), requests=rows,
        samples=[dict(time_ns=i * NS, active=1, server_queued=0, client_pending=0) for i in range(181)],
        decode_only=True, boundary_tokens_excluded=True, decode_tokens_per_request=512,
        precheck_skipped=False, drained=True,
    )


def test_counts_actual_delivery_including_warmup_carry_in_and_excluding_stop():
    point = output_flatness(uniform_trace())
    assert point["flat"]
    assert point["bin_counts"]["tokens"] == [5120] * 12
    assert point["output_tokens_s"] == 512
    assert point["coalesced_sse_intervals_crossing_window_boundary"] == 2
    assert point["coalesced_sse_tokens_crossing_internal_edges"] == [512] * 11


def test_same_total_can_fail_burst_or_drift_independently():
    trace = uniform_trace()
    for i in (99, 100):
        trace["requests"][i].update(events=[[111 * NS, 512]], completed_ns=111 * NS)
    result = output_flatness(trace)
    assert result["output_tokens_s"] == 512
    assert result["bins_pass"] is False and result["head_tail_pass"] is True

    trace = uniform_trace()
    for i in (59, 69):
        trace["requests"][i].update(events=[[(i + 91) * NS, 512]], completed_ns=(i + 91) * NS)
    result = output_flatness(trace)
    assert result["output_tokens_s"] == 512
    assert result["bins_pass"] is True and result["head_tail_pass"] is False
    assert result["max_relative_bin_deviation"] == pytest.approx(0.10)


def save(path, value):
    raw = json.dumps(value).encode()
    path.write_bytes(raw)
    return dict(path=path.name, sha256=sha256(raw).hexdigest())


@pytest.mark.parametrize("independent", (False, True))
def test_private_run_cli_preserves_original_queue_verdict_and_filters_contents(
        monkeypatch, tmp_path, capsys, independent):
    trace = uniform_trace()
    # Slow each request by a growing amount while keeping SSE delivery flat
    # during the measured window. Native completions can lag token delivery.
    for i, row in enumerate(trace["requests"]):
        row["completed_ns"] += i * NS
    for i, row in enumerate(trace["samples"]):
        row["server_queued"] = i // 2
    source = summarize(trace, warmup_ns=60 * NS, window_ns=120 * NS)
    assert source["stable"] is False
    assert "overload_queue_growth" in source["reasons"]
    sources = [dict(source_rid=f"source-{i}") for i in range(16)]
    identity = dict(wave_identity="a" * 64, capsule_sha256="b" * 64,
                    source_bank_sha256=sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest())
    plan = dict(identity, schema="minimax-arrival-manifest-v1", tp_size=8, decode_tokens=512,
                target_rps=1, sources=sources,
                arrivals=[dict(transport_rid=row["transport_rid"], source_rid=row["source_rid"], at_s=i)
                          for i, row in enumerate(trace["requests"])],
                phases=[dict(name="warmup", start_s=0, end_s=60), dict(name="measured", start_s=60, end_s=180),
                        dict(name="drain", start_s=180, end_s=420)])
    prep = dict(identity, series="A", rates=[1], warmup_s=60, measured_s=120, drain_s=240,
                plan_paths=[save(tmp_path / "plan.json", plan)])
    if independent:
        scope = dict(comparison_scope="independent_resident_capacity", selection_contrast=False)
        prep.update(scope)
        source.update(scope)

        def independent_chart(roots):
            assert roots == [tmp_path]
            return dict(scope, points=[dict(target_rps=1, status="overload")])

        monkeypatch.setattr(flatness, "aggregate_curves", independent_chart)
    save(tmp_path / "arrival-plan.json", prep)
    save(tmp_path / "arrival-complete.json", dict(preparation=prep, points=[source], history_points=[]))
    point = tmp_path / "point-00"
    point.mkdir()
    save(point / "summary.json", source)
    save(point / "private-trace.json", trace)
    save(point / "drain-receipt.json", dict(complete=True, client_complete=True, server_empty=True,
                                          expected_requests=180, successful_requests=180,
                                          last_completion_ns=trace["requests"][-1]["completed_ns"]))
    events = tmp_path / "arrival-events"
    events.mkdir()
    (events / "arrival-rank-0.jsonl").write_text("".join(
        json.dumps(dict(rank=0, event="received", rid=row["transport_rid"], time_ns=row["received_ns"])) + "\n"
        for row in trace["requests"]), encoding="utf-8")
    main(["--root", str(tmp_path), "--rate", "1"])
    output = capsys.readouterr().out
    report = json.loads(output)
    result, = report["points"]
    assert result["served_output"]["flat"] is True
    assert result["original_verdict"]["steady_tokens_s"] is None
    assert result["original_verdict"]["reasons"] == source["reasons"]
    assert "private-0" not in output and "source-0" not in output
    if independent:
        assert report["comparison_scope"] == "independent_resident_capacity"
        assert report["selection_contrast"] is False
        assert result["independent_capacity_status"] == "overload"
        save(point / "private-trace.json", dict(trace, profiled=True))
        with pytest.raises(ValueError, match="profiled"):
            analyze(tmp_path)

    tampered = deepcopy(trace)
    tampered["requests"][2]["received_ns"] += 1
    save(point / "private-trace.json", tampered)
    with pytest.raises(ValueError, match="scheduler intake"):
        analyze(tmp_path)
