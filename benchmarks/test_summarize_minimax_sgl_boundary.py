import json
from hashlib import sha256

import pytest

from benchmarks.minimax_pd_steady import wave_identity
from benchmarks.summarize_minimax_sgl_boundary import aggregate


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def state(ordinal, level=0):
    return dict(ordinal=ordinal, level=level, fill_pending=False, offloaded_units=8 * level,
                total_units=60, offloaded_layers=list(range(8 * level)))


def run(root, batch, *, mixed=None, finished=True):
    wave = [dict(rid=f"b1-import-{i + 100:016x}", sha=f"{i + 200:064x}",
                 input_sha=f"{i + 300:064x}", length=9000 + i, first=9100 + i)
            for i in range(batch)]
    graph = {"decode": {"backend": "full", "bs": [batch]}, "prefill": {"backend": "disabled"}}
    identity = wave_identity(wave, 4)
    config = dict(model="minimax_m3", mode="steady", layers={"always_offload": []},
                  controller={"initial_level": 0, "min_level": 0, "max_level": 2},
                  slo=None, features={"slo_admission": False})
    config_name = f"config-{batch}.json"
    save(root.parent / config_name, config)
    save(root / "plan.json", dict(arm="D", tp_size=4, split="validation", batch=batch,
         steps=256, warm=32, decode_outputs=512, stream=True, host_budget_gib_per_rank=8,
         requested_host_ratio=None, identity=identity, config_pair_sha256=f"{batch:064x}",
         cmd=["python", "--port", str(8100 + batch), "--max-running-requests", str(batch),
              "--cuda-graph-config", json.dumps(graph), "--hisparse-elastic-config", f"/job/{config_name}",
              "--context-length", "13056"]))
    save(root / "wave.json", wave)
    save(root / "tp4-receiver-overlay.json", dict(variant="tp4", source_sha256={"source": "c"*64},
                                                  patched_sha256={"source": "d"*64}, import_identity=identity))
    save(root / "sparse-kernel-overlay.json", dict(source_sha256="c"*64, patched_sha256="e"*64))
    spec = dict(directory=root.name, source_sha256="a"*64, checkpoint_sha256="b"*64)
    if not finished:
        return spec, wave
    outputs = [dict(rid=entry["rid"], decode_count=512) for entry in wave]
    name = "complete.json" if mixed is None else "diagnostic-summary.json"
    save(root / name, dict(
        client_outputs_verified=True, identity=identity, arm="D", tp_size=4, batch=batch,
        steps=256, warmup_steps=32, profile_range=None, outputs=outputs,
        output_consistency=dict(status="matching" if mixed is None else "suffix_mismatch",
                                matching_requests=batch if mixed is None else 0),
        independent_native_reference_verified=False,
        client_cadence=dict(whole_window_tokens_s=320.8, private="secret"),
        gpu_clocks={"0": dict(samples=4, sm_mhz=[1410, 1410], memory_mhz=[1593, 1593], uuid="secret")},
    ))
    for rank in range(4):
        save(root / "events" / f"steady-rank-{rank}.json", dict(
            rank=rank, start_ordinal=33, stop_ordinal_exclusive=289, real_B=batch, native_overlap=True,
            profile_range=None, returned_graphs=513, outputs=outputs, import_state=state(0),
            decode_steps=512, actual_batch=batch, full_graph_ordinals=list(range(1, 513)),
            transition_trace=dict(first_decode=state(1), complete_through=512,
                                  committed=[] if mixed is None else [state(mixed, 1)]),
            cuda_elapsed_ms=6400 + rank,
        ))
        for entry in wave:
            save(root / "events" / entry["rid"] / f"import-rank-{rank}.json", dict(
                rank=rank, manifest=entry["sha"], rows=entry["length"], readback_layers=60,
                first_token=entry["first"], rid_sha256=sha256(entry["rid"].encode()).hexdigest(),
            ))
    return spec, wave


def test_summarizes_private_artifacts_redacts_and_marks_transition(tmp_path):
    resident, _ = run(tmp_path / "B8", 8)
    failed, _ = run(tmp_path / "B9-failed", 9, finished=False)
    mixed, wave = run(tmp_path / "B9", 9, mixed=100)
    manifest = tmp_path / "manifest.json"
    save(manifest, dict(path_map={"/job": "."},
                        runs=[resident, dict(failed, use_for_boundary=False), mixed]))
    report = aggregate(manifest)["D"]
    assert report["boundary"]["first_mixed_B"] == 9
    assert report["searched_from_B"] == 8
    assert report["lower_B_outside_search"] == [1, 7]
    result = report["trials"][-1]
    assert result["ordered_prompt_lengths"] == [row["length"] for row in wave]
    assert result["summary_kind"] == "diagnostic-summary.json"
    assert result["output_consistency"] == "suffix_mismatch"
    assert result["full_batch_graph_steps_per_rank"] == [512]*4
    assert result["window"]["kind"] == "contains-transition"
    assert [(row["first"], row["last"]) for row in result["window"]["segments"]] == [(33, 99), (100, 288)]
    assert report["excluded_attempts"][0]["reason"] == "missing-completion"
    exported = json.dumps(report)
    for private in ("secret", wave[0]["rid"], wave[0]["input_sha"], wave[0]["sha"]):
        assert private not in exported


def test_missing_rank_import_blocks_boundary_and_source_series_mismatch_raises(tmp_path):
    resident, _ = run(tmp_path / "B8", 8)
    mixed, wave = run(tmp_path / "B9", 9, mixed=20)
    manifest = tmp_path / "manifest.json"
    save(manifest, dict(path_map={"/job": "."}, runs=[resident, mixed]))
    report = aggregate(manifest)["D"]
    assert report["trials"][-1]["window"]["kind"] == "homogeneous-mixed"
    (tmp_path / "B9" / "events" / wave[0]["rid"] / "import-rank-3.json").unlink()
    report = aggregate(manifest)["D"]
    assert report["boundary"] is None and report["trials"][-1]["placement"] == "unknown"
    save(manifest, dict(path_map={"/job": "."}, runs=[resident, dict(mixed, source_sha256="f"*64)]))
    with pytest.raises(ValueError, match="search settings"):
        aggregate(manifest)


def test_keeps_context_length_in_series_identity(tmp_path):
    resident, _ = run(tmp_path / "B8", 8)
    mixed, _ = run(tmp_path / "B9", 9, mixed=20)
    plan_path = tmp_path / "B9" / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    plan["cmd"][-1] = "13184"
    save(plan_path, plan)
    manifest = tmp_path / "manifest.json"
    save(manifest, dict(path_map={"/job": "."}, runs=[resident, mixed]))
    with pytest.raises(ValueError, match="search settings"):
        aggregate(manifest)


def test_reader_reports_coarse_and_refined_brackets(tmp_path):
    trials = [(8, None), (16, None), (24, 66), (20, 90), (18, None), (19, 120)]
    runs = [run(tmp_path / f"B{batch}", batch, mixed=ordinal)[0] for batch, ordinal in trials]
    manifest = tmp_path / "manifest.json"
    save(manifest, dict(path_map={"/job": "."}, runs=runs[:3]))
    report = aggregate(manifest)["D"]
    assert report["brackets"] == [dict(resident_B=16, mixed_B=24, adjacent=False, interior_attempted_B=[])]
    save(manifest, dict(path_map={"/job": "."}, runs=runs))
    report = aggregate(manifest)["D"]
    assert report["boundary"]["first_mixed_B"] == 19
    assert report["observed_B"] == [8, 16, 18, 19, 20, 24]
