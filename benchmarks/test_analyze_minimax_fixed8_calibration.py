from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from benchmarks import analyze_minimax_fixed8_calibration as analyzer
from benchmarks import minimax_fixed_calibration, minimax_policy_pair, minimax_random_residency


def write(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def block(tmp_path):
    target = analyzer.TARGET_BYTES
    heldout = tmp_path / "heldout.json"
    wave = [dict(rid=f"private-{index}", sha=f"source-{index}", input_sha=f"prompt-{index}",
                 length=25_000 + index) for index in range(32)]
    write(heldout, dict(split="validation", rids=[row["rid"] for row in wave]))
    auto = tmp_path / "auto"
    minimax_policy_pair.generate(SimpleNamespace(
        heldout_wave=heldout, out=auto, open_swe_scan=None, managed=48, group_size=8, initial_level=None,
        fixed_level=None, pressure_only=True, slo_ms=None, mem_fraction=.94, host_ratio=2,
        host_budget_gib_per_rank=None, interval_steps=8, dwell_steps=512, backfill_gbps=6.0,
        baseline_index_vmm=True, resident_ingress_block_quota=8,
    ))
    t0, t8 = minimax_fixed_calibration.derive(
        auto / "pair.json", auto / "D.json", auto / "E.json", heldout, tmp_path / "policies")
    random8, *_ = minimax_random_residency.generate(
        t8 / "pair.json", t8 / "D.json", t8 / "E.json", tmp_path / "random")
    identity = sha256(json.dumps([(row["sha"], row["input_sha"]) for row in wave]).encode()).hexdigest()
    for label, policy, level, ms in zip(analyzer.ARMS, (t0, t8, random8), (0, 1, 1), (35, 36, 38), strict=True):
        root = tmp_path / label
        raw, outputs = [], []
        for index, entry in enumerate(wave):
            continuation = [7] * 512
            if label == "R8" and index == 0:
                continuation[4] = 9
            raw.append(dict(rid=entry["rid"], output_ids=[1, *continuation]))
            digest = sha256(json.dumps(continuation, separators=(",", ":")).encode()).hexdigest()
            outputs.append(dict(rid=entry["rid"], first=1, count=513, decode_count=512, sha256=digest))
        write(root / "private-client-outputs.json", raw)
        pair = (policy / "pair.json").read_bytes()
        layers = sorted(json.loads(pair)["groups"][0]) if level else []
        common = dict(arm="D", tp_size=8, batch=32, steps=256, identity=identity,
                      config_pair_sha256=sha256(pair).hexdigest())
        cmd = ["--model-path", "/model", "--port", str(9980 + ms), "--max-running-requests", "32",
               "--cuda-graph-config", '{"decode":{"backend":"full","bs":[32]}}']
        write(root / "plan.json", dict(common, warm=32, decode_outputs=512, requested_host_ratio=2,
                                       host_budget_gib_per_rank=None, allow_output_differences=True,
                                       stream=False, cmd=cmd))
        write(root / "wave.json", wave)
        rank_receipts = []
        resident = sorted(set(range(60)) - set(layers))
        prompt_rows = sum(row["length"] for row in wave)
        readback = dict(requests=32, positions_per_layer=128, layers=resident,
                        tp8_full_readback=dict(layers=resident, prompt_rows=prompt_rows,
                                               compared_kv_rows=2 * len(resident) * prompt_rows))
        capacity = dict(active_level=level, device_main_and_index_bytes=target, host_main_bytes=target,
                        active_logical_rows=940_800, active_hot_rows=150_272)
        for rank in range(8):
            gpu_ms, host_ms = (ms - rank / 10) * 256, (ms + .05 + rank / 10) * 256
            state = dict(level=level, fill_pending=False, offloaded_layers=layers,
                         offloaded_units=len(layers), total_units=60)
            snapshot = dict(rank=rank, real_B=32, actual_batch=32, returned_graphs=512,
                            native_overlap=True, start_ordinal=33, stop_ordinal_exclusive=289,
                            host_start_ns=10, host_stop_ns=10 + round(host_ms * 1e6),
                            host_elapsed_ms=host_ms, cuda_elapsed_ms=gpu_ms, decode_steps=512,
                            import_state=dict(state, ordinal=0), full_graph_ordinals=list(range(1, 513)),
                            fill_changes=[], transition_trace=dict(complete_through=512, committed=[],
                                                                  first_decode=dict(state, ordinal=1)),
                            profile_range=None, outputs=outputs, gpu_uuid=str(rank),
                            resident_import_proof=readback,
                            capacity_at_release=capacity, capacity_at_end=capacity)
            write(root / "events" / f"steady-rank-{rank}.json", snapshot)
            rank_receipts.append(snapshot)
        summary = dict(common, outputs=outputs, warmup_steps=32, tp8_capsule_sha256="a" * 64,
                       profile_range=None, client_outputs_verified=True, rank_gpu_uuids=list(map(str, range(8))),
                       capacity_at_release=[capacity] * 8, capacity_at_end=[capacity] * 8,
                       resident_import_readback_per_rank=[readback] * 8,
                       rank_clocks_ms=rank_receipts, independent_native_reference_verified=label != "R8",
                       output_consistency=dict(status="suffix_mismatch" if label == "R8" else "matching",
                                               matching_requests=1 if label == "R8" else 32))
        for clock in ("cuda", "host"):
            summary[f"{clock}_tokens_per_s"] = 1000 * 32 * 256 / max(
                row[f"{clock}_elapsed_ms"] for row in rank_receipts)
        write(root / ("performance-complete.json" if label == "R8" else "complete.json"), summary)
        budget_events = [
            (rank, event)
            for rank in range(8)
            for event in (dict(event="minimax_kv_budget_profile", target_bytes=target, profiled_bytes=target + 1,
                               world_votes=[[target, target + 1, None]] * 8),
                          dict(event="minimax_kv_budget_config", target_bytes=target,
                               max_total_num_tokens=940800, max_running_requests=32))
        ]
        log = root / "worker/server.log"
        log.parent.mkdir()
        log.write_text("".join(f"[TP{rank}] {json.dumps(event)}\n" for rank, event in budget_events), encoding="utf-8")
    return tmp_path


def test_observed_contrasts_and_historical_model_predictions(block):
    report = analyzer.analyze(block)
    assert report["ordinals"] == [33, 288]
    assert report["arms"]["R8"]["output_consistency"]["status"] == "suffix_mismatch"
    assert report["arms"]["T0"]["clocks"]["cuda"]["slowest_rank_step_ms"] == 35
    assert report["arms"]["T0"]["clocks"]["host"]["slowest_rank_step_ms"] == pytest.approx(35.75)
    assert report["contrasts"]["T8_minus_T0"]["predicted_step_ms"] == pytest.approx(1.806457609)
    assert report["contrasts"]["R8_minus_T0"]["predicted_step_ms"] == pytest.approx(3.909526410)
    assert report["contrasts"]["R8_minus_T8"]["observed_step_ms"]["cuda"] == 2
    assert "private-0" not in json.dumps(report)


def test_cross_arm_suffix_counts_and_optional_private_divergence(block):
    report = analyzer.analyze(block)
    pairs = report["cross_arm_suffix_comparisons"]
    assert report["logit_parity_measured"] is False
    assert report["all_three_arm_exact_decode_suffix_matches"] == 31
    assert pairs["T8_minus_T0"]["exact_decode_suffix_matches"] == 32
    assert pairs["R8_minus_T0"] == pairs["R8_minus_T8"] == dict(
        compared_requests=32, exact_decode_suffix_matches=31, differing_decode_suffixes=1,
        first_divergence_by_decode_ordinal={5: 1},
    )
    (block / "R8/private-client-outputs.json").unlink()
    missing = analyzer.analyze(block)["cross_arm_suffix_comparisons"]["R8_minus_T0"]
    assert missing["exact_decode_suffix_matches"] == 31
    assert missing["first_divergence_by_decode_ordinal"] is None


def test_raw_output_divergence_requires_proof_binding(block):
    path = block / "R8/private-client-outputs.json"
    rows = json.loads(path.read_text())
    rows[0]["output_ids"][-1] = 100
    write(path, rows)
    with pytest.raises(ValueError, match="private output suffix differs"):
        analyzer.analyze(block)


@pytest.mark.parametrize("failure", ["capsule", "transition", "budget", "suffix"])
def test_rejects_unmatched_or_unqualified_run(block, failure):
    if failure == "capsule":
        path = block / "T8/complete.json"
        row = json.loads(path.read_text())
        row["tp8_capsule_sha256"] = "b" * 64
    elif failure == "transition":
        path = block / "T8/events/steady-rank-7.json"
        row = json.loads(path.read_text())
        row["transition_trace"]["committed"].append(dict(ordinal=90, level=1))
    elif failure == "suffix":
        path = block / "R8/plan.json"
        row = json.loads(path.read_text())
        row["allow_output_differences"] = False
    else:
        path = block / "T8/worker/server.log"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    if failure != "budget":
        write(path, row)
    with pytest.raises(ValueError, match="capsule|placement|budget|suffix mismatch"):
        analyzer.analyze(block)
