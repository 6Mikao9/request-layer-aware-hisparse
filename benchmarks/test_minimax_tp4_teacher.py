from array import array
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from benchmarks import minimax_tp4_teacher as teacher
from benchmarks import minimax_tp4_teacher_worker as worker


def test_startup_probe_preserves_baseline_hook_and_chained_graph_startup(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    probe = repo / "benchmarks/minimax_tp4_teacher_probe"
    kit, graph = (tmp_path / path for path in ("kit", "graph"))
    kit.mkdir()
    graph.mkdir()
    (kit / "sitecustomize.py").write_text(
        "import os\n"
        "from runtime.compat.singleton_nccl import install_import_hook\n"
        "from benchmarks.minimax_startup_probe import run_base_sitecustomize\n"
        "assert install_import_hook()\n"
        "os.environ['HOOKS_TEST_ONLY'] = 'singleton'\n"
        "run_base_sitecustomize(__file__)\n"
    )
    (graph / "sitecustomize.py").write_text(
        "import os, sys\n"
        "from types import ModuleType\n"
        "assert sys.modules['sitecustomize'].__file__ == __file__\n"
        "os.environ['HOOKS_TEST_ONLY'] += ',graph'\n"
        "worker = ModuleType('benchmarks.minimax_tp4_teacher_worker')\n"
        "def enable():\n"
        "    assert any(type(finder).__name__ == '_ParallelStateFinder' for finder in sys.meta_path)\n"
        "    os.environ['HOOKS_TEST_ONLY'] += ',teacher'\n"
        "worker.enable = enable\n"
        "worker.PINS = {'fake_pinned_target': 'hash'}\n"
        "sys.modules[worker.__name__] = worker\n"
    )
    env = dict(os.environ, HISPARSE_REUSE_SINGLETON_NCCL="1")
    result_code = (
        "import os, sitecustomize, sys; "
        "assert 'minimax_tp4_teacher_probe' not in os.pathsep.join(sys.path); "
        "assert 'graph' in sitecustomize.__file__; "
        "print(os.environ['HOOKS_TEST_ONLY'])"
    )
    for paths, teacher_enabled, expected in (
            ((kit, graph, repo), False, "singleton,graph"),
            ((probe, kit, graph, repo), False, "singleton,graph"),
            ((probe, kit, graph, repo), True, "singleton,graph,teacher")):
        run_env = dict(env, PYTHONPATH=os.pathsep.join(map(str, paths)))
        run_env.pop(worker.ENV, None)
        if teacher_enabled:
            run_env[worker.ENV] = "stub-config"
        result = subprocess.run([sys.executable, "-c", result_code], env=run_env,
                                capture_output=True, text=True, check=True)
        assert result.stdout.strip() == expected
        assert not result.stderr


def test_probe_startup_fails_closed_when_base_hook_errors(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    probe = repo / "benchmarks/minimax_tp4_teacher_probe"
    (tmp_path / "sitecustomize.py").write_text("raise RuntimeError('required startup failed')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (probe, tmp_path, repo))),
               **{worker.ENV: "stub-config"})
    result = subprocess.run([sys.executable, "-c", "print('unreachable')"], env=env,
                            capture_output=True, text=True)
    assert result.returncode != 0 and "required startup failed" in result.stderr
    assert "unreachable" not in result.stdout


def test_imported_prompt_array_and_actual_forward_input_are_verified():
    cfg = dict(rids=["req"], lengths=[2], input_sha=[worker.digest_ids([4, 5])], tokens=[[7, 8]])
    req = SimpleNamespace(rid="req", origin_input_ids=array("i", [4, 5]))
    worker.check_prompt_rows([req], cfg)
    req.origin_input_ids[1] = 6
    with pytest.raises(ValueError, match="differs from sealed"):
        worker.check_prompt_rows([req], cfg)
    batch = SimpleNamespace(input_ids=torch.tensor([7]))
    assert worker.verify_prefix(batch, 1, cfg) == worker.digest_ids([7])
    with pytest.raises(ValueError, match="exact teacher prefixes"):
        worker.verify_prefix(batch, 2, cfg)


def test_b14_live_graph_rejects_a_tampered_batch_size(monkeypatch):
    rids = [str(i) for i in range(14)]
    scores = torch.zeros((1, 14, 16), dtype=torch.int32)
    cfg = dict(batch=14, rids=rids, lengths=[24_000] * 14)
    monkeypatch.setattr(worker, "config", lambda: cfg)
    monkeypatch.setattr(worker, "snapshots", {})
    monkeypatch.setattr(worker, "selector_geometry", {})
    batch = SimpleNamespace(rids=rids, batch_size=14, seq_lens=torch.full((14,), 24_001),
                            forward_mode=SimpleNamespace(is_decode=lambda: True))
    assert worker.ordinal(batch) == 1

    def fake_sparse_op(indices):
        worker.topk(indices, 128, 16, 1, 2)

    def fake_backend(layer):
        fake_sparse_op(scores)
        fake_sparse_op(torch.ones((1, 32, 16), dtype=torch.int32))

    fake_backend(SimpleNamespace(layer_id=0))
    assert worker.snapshots[0].shape == scores.shape
    assert not worker.snapshots[0].any()
    batch.batch_size = 15
    with pytest.raises(ValueError, match="actual sealed batch"):
        worker.ordinal(batch)


def test_graph_staging_attestation_checks_captured_slots_at_probe_only(monkeypatch):
    batch_size, step = 14, 192
    lengths = [16_384 + i for i in range(batch_size)]
    wanted = [27 + i for i in range(batch_size)]
    slots = [2 * i + 9 for i in range(batch_size)]
    cfg = dict(batch=batch_size, lengths=lengths, tokens=[[x] * step for x in wanted])
    seq = torch.tensor(lengths) + step
    live = dict(input_ids=torch.tensor(wanted), positions=seq - 1, seq_lens=seq,
                req_pool_indices=torch.tensor(slots), out_cache_loc=torch.arange(512, 512 + batch_size),
                seq_lens_cpu=seq.clone())
    batch = SimpleNamespace(**live)
    staged = {key: torch.empty_like(value) for key, value in live.items()}
    registry = SimpleNamespace(get_slot=lambda key: SimpleNamespace(slice_for=lambda *_shape: staged[key]))
    runner = SimpleNamespace(buffer_registry=registry, raw_bs=batch_size, raw_num_token=batch_size,
                             _replay_graph_key=SimpleNamespace(size=batch_size))
    monkeypatch.setattr(worker, "config", lambda: cfg)
    monkeypatch.setattr(worker, "prompt_slots", slots)
    monkeypatch.setattr(worker, "active_graph_probe", None)

    def load(runner, incoming):
        for key, dest in staged.items():
            dest.copy_(getattr(incoming, key))

    worker.wrap_graph_load(load)(runner, batch)  # No context, no graph attestation.
    active = dict(batch=batch, step=step, proof=None, seen=False, save_inputs=True,
                  check_tail=False, tail_proof=None)
    monkeypatch.setattr(worker, "active_graph_probe", active)
    worker.wrap_graph_load(load)(runner, batch)
    proof = active["proof"]
    assert proof["staged"]["positions"] == [length + step - 1 for length in lengths]
    assert proof["staged"]["out_cache_loc"] == list(range(512, 512 + batch_size))
    assert proof["admitted_slots"] == slots
    staged["positions"].fill_(-1)  # Snapshot must outlive reuse of the exact Graph buffer.
    worker.validate_graph_input_proof(proof, step, cfg)
    proof["staged"]["positions"][0] += 1
    with pytest.raises(ValueError, match="staging mismatch for positions"):
        worker.validate_graph_input_proof(proof, step, cfg)
    proof["staged"]["positions"][0] -= 1
    proof["live"]["positions"][0] += 1
    proof["staged"]["positions"][0] += 1
    with pytest.raises(ValueError, match="violates the sealed positions"):
        worker.validate_graph_input_proof(proof, step, cfg)


def test_graph_staging_rejects_wrong_request_binding_and_bucket():
    cfg = dict(batch=2, lengths=[64, 96], tokens=[[35], [36]])
    fields = {"input_ids": [35, 36], "positions": [64, 96], "seq_lens": [65, 97],
              "req_pool_indices": [2, 3], "out_cache_loc": [11, 22], "seq_lens_cpu": [65, 97]}
    proof = dict(bucket=2, live_batch=2, live_tokens=2, live=fields, staged=fields, admitted_slots=[2, 3])
    worker.validate_graph_input_proof(proof, 1, cfg)
    with pytest.raises(ValueError, match="differ from admitted requests"):
        worker.validate_graph_input_proof(proof, 1, cfg, expected_slots=[3, 2])
    with pytest.raises(ValueError, match="exact unpadded decode batch"):
        worker.validate_graph_input_proof(proof | {"bucket": 4}, 1, cfg)


def test_kv_tail_checks_all_real_steps_but_keeps_raw_only_at_probes(monkeypatch):
    cfg = dict(batch=2, graph_input_proof=True, kv_tail_proof=True, probes=[1, 512])
    coordinator = object()
    batch = SimpleNamespace(hisparse_coordinator=coordinator)
    runner = SimpleNamespace(model_runner=SimpleNamespace(hisparse_coordinator=coordinator),
                             raw_bs=2, raw_num_token=2, _replay_graph_key=SimpleNamespace(size=2))
    calls, initialized = [], []

    def tail(c, live, step, settings):
        assert c is coordinator and live is batch and settings is cfg
        calls.append(step)
        return {"test_tensor": torch.tensor(step)} if step in cfg["probes"] else None

    monkeypatch.setitem(sys.modules, "benchmarks.minimax_kv_tail_proof", SimpleNamespace(
        snapshot_tail=tail, observe_first_decode=lambda c, settings: initialized.append((c, settings))))
    monkeypatch.setattr(worker, "config", lambda: cfg)
    monkeypatch.setattr(worker, "tail_checked", 0)
    monkeypatch.setattr(worker, "graph_staging_inputs", lambda *_: {})
    monkeypatch.setattr(worker, "active_graph_probe", None)
    staged = worker.wrap_graph_load(lambda *_: None)
    staged(runner, batch)  # Capture and warmup Graph loads have no active context.
    assert calls == []

    for step in range(1, 513):
        probe = dict(batch=batch, step=step, seen=False, save_inputs=step in cfg["probes"],
                     check_tail=step >= 2, observe_tail=step == 1, proof=None, tail_proof=None)
        monkeypatch.setattr(worker, "active_graph_probe", probe)
        staged(runner, batch)
        assert probe["seen"]
        if step == 512:
            assert probe["tail_proof"]["test_tensor"].item() == 512
        else:
            assert probe["tail_proof"] is None
    assert worker.tail_checked == 511
    assert calls == list(range(2, 513))
    assert initialized == [(coordinator, cfg)]
    with pytest.raises(ValueError, match="one Graph staging operation"):
        staged(runner, batch)


def test_kv_tail_terminal_requires_full_511_checks_even_when_last_probe_is_192(tmp_path):
    cfg = dict(arm="D", identity="wave", batch=2, rids=["a", "b"], lengths=[10, 18],
               input_sha=["a", "b"], tokens=[[2] * 513] * 2, out=str(tmp_path),
               probes=[1, 192], graph_input_proof=True, kv_tail_proof=True)
    worker.validate_proof_modes(cfg)
    for rank in range(4):
        (tmp_path / f"terminal-{rank}.json").write_text(json.dumps(dict(
            rank=rank, forwards=512, samples=512, prompt_verified=True, clean_mismatches=[],
            kv_tail_checked_steps=511)))
    receipt = teacher.terminal(cfg, dict(arm="D", batch=2))
    assert receipt["forced_steps"] == 512 and receipt["kv_tail_checked_steps_per_rank"] == 511
    path = tmp_path / "terminal-3.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"kv_tail_checked_steps": 510}))
    with pytest.raises(ValueError, match="worker coverage"):
        teacher.terminal(cfg, dict(arm="D", batch=2))
    with pytest.raises(ValueError, match="requires Graph input proof"):
        worker.validate_proof_modes(cfg | {"graph_input_proof": False})


def kv_tail_snapshot(modes, slots=(7, 3)):
    batch, step, rank = 2, 33, 3
    cfg = dict(arm="D", batch=batch, lengths=[512, 640])
    graph_input = {"staged": {"req_pool_indices": list(slots)}}
    checked = [i for i, mode in enumerate(modes) if not mode]
    source = torch.zeros((2, 60, batch, 1, 128), dtype=torch.bfloat16)
    proof = dict(schema="minimax-previous-token-backup-v1", step=step, rank=rank,
                 timing_qualified=False, resident_host_not_compared=True, records=torch.tensor([543, 671]),
                 request_slots=torch.tensor(slots), host_indices=torch.tensor([23, 32]), modes=modes,
                 checked_layers=checked, source=source, backed=source[:, checked].clone(),
                 byte_equal=torch.ones((2, len(checked), batch), dtype=torch.bool))
    return proof, (step, rank, cfg, graph_input)


@pytest.mark.parametrize("resident", [0, 56, 60])
def test_kv_tail_snapshot_rechecks_bytes_and_reports_resident_scope(resident):
    proof, args = kv_tail_snapshot([1] * resident + [0] * (60 - resident))
    result = teacher.validate_tail_snapshot(proof, *args)
    assert result == dict(host_compared_layers=60 - resident, resident_host_not_compared_layers=resident)
    proof, args = kv_tail_snapshot([1] * resident + [0] * (60 - resident), slots=(31, 88))
    assert teacher.validate_tail_snapshot(proof, *args) == result  # Different physical slots are valid.


def test_kv_tail_snapshot_rejects_corrupt_or_unverifiable_proofs():
    proof, args = kv_tail_snapshot([1] * 58 + [0, 0])
    with pytest.raises(ValueError, match="missing or invalid teacher KV tail proof"):
        teacher.validate_tail_snapshot(None, *args)
    with pytest.raises(ValueError, match="missing or invalid teacher KV tail proof"):
        teacher.validate_tail_snapshot({}, *args)
    with pytest.raises(ValueError, match="probe identity"):
        teacher.validate_tail_snapshot(proof | {"rank": 2}, *args)
    with pytest.raises(ValueError, match="record ordinals"):
        teacher.validate_tail_snapshot(proof | {"records": torch.tensor([544, 671])}, *args)
    with pytest.raises(ValueError, match="request slots differ"):
        teacher.validate_tail_snapshot(proof | {"request_slots": torch.tensor([3, 7])}, *args)
    with pytest.raises(ValueError, match="checked layers differ"):
        teacher.validate_tail_snapshot(proof | {"checked_layers": [57, 59]}, *args)
    with pytest.raises(ValueError, match="source dtype, device, or shape"):
        teacher.validate_tail_snapshot(proof | {"source": proof["source"].float()}, *args)
    with pytest.raises(ValueError, match="byte_equal dtype, device, or shape"):
        teacher.validate_tail_snapshot(proof | {"byte_equal": torch.ones(1, dtype=torch.bool)}, *args)
    with pytest.raises(ValueError, match="saved host bytes"):
        teacher.validate_tail_snapshot(proof | {"byte_equal": ~proof["byte_equal"]}, *args)
    # +0 and -0 are numerically equal but the signed zero differs bytewise.
    mutated = proof["backed"].clone()
    mutated[1, 1, 0, 0, 9] = -0.0
    assert torch.equal(mutated, proof["backed"])
    with pytest.raises(ValueError, match="saved host bytes"):
        teacher.validate_tail_snapshot(proof | {"backed": mutated}, *args)

    journal = {key: proof[key].tolist() for key in ("records", "request_slots", "host_indices")}
    journal.update(modes=proof["modes"], checked_layers=proof["checked_layers"],
                   sha256=sha256(proof["source"].view(torch.uint8).numpy().tobytes()).hexdigest())
    assert teacher.validate_tail_snapshot(proof, *args, journal=journal)["host_compared_layers"] == 2
    with pytest.raises(ValueError, match="differs from its verified journal entry"):
        teacher.validate_tail_snapshot(proof, *args, journal=journal | {"sha256": "a" * 64})


@pytest.mark.parametrize("batch,tp", [(14, 4), (32, 4), (32, 8)])
def test_same_prefix_pair_checks_every_vocab_value_and_rank_topk(tmp_path, batch, tp):
    runs = [tmp_path / arm for arm in ("B", "D")]
    cfg = dict(batch=batch, tp_size=tp, rids=[str(i) for i in range(batch)], lengths=[512] * batch,
               input_sha=[worker.digest_ids([i]) for i in range(batch)], tokens=[[7, 1]] * batch,
               identity="wave", projection={}, reference_config="reference", probes=[1],
               graph_input_proof=batch == 14 or tp == 8)
    if tp == 8:
        cfg.update(tp8_capsule_sha256="a" * 64, teacher_source_arm="ref")

    def save(path, data):
        path.write_text(json.dumps(data))

    def evidence(arm, delta, changed=False, order_only=False, historical_disagrees=False, name=None):
        run = tmp_path / (name or arm)
        directory = run / "teacher"
        directory.mkdir(parents=True, exist_ok=True)
        config = cfg | dict(arm=arm, out=str(directory))
        if historical_disagrees:
            config["tokens"] = [[7, 0]] * batch
        save(directory / "config.json", config)
        save(run / "plan.json", dict(
            batch=batch, tp_size=tp, identity="wave", arm=arm, decode_outputs=512, sglang_max_new_tokens=513,
            steps=256, warm=32, host_budget_gib_per_rank=12, requested_host_ratio=2,
            cmd=["engine", "--port", "31120" if name else "31119", "--mem-fraction-static", "0.94"],
        ))
        logits = torch.tensor([[0.0, 2.0, delta]] * batch)
        for rank in range(tp):
            mismatches = []
            if historical_disagrees and arm == "B":
                mismatches = [dict(step=1, rows=list(range(batch)))]
                save(directory / f"first-clean-mismatch-{rank}.json",
                     mismatches[0] | dict(raw=f"001-raw-{rank}.pt", native=[1] * batch))
            save(directory / f"terminal-{rank}.json", dict(rank=rank, forwards=1, samples=1,
                                                           prompt_verified=True, clean_mismatches=mismatches))
            save(directory / f"001-natural-{rank}.json", [1] * batch)
            blocks = torch.tensor([0, 1, 2, 3, 4] + [-1] * 11).repeat(60, batch, 1)
            if order_only:
                blocks[0, 0, :2] = torch.tensor([1, 0])
            if changed and rank == 3:
                blocks[59, batch - 1, 1] = 2  # corrupt duplicate / set difference
            raw = dict(step=1, rank=rank, blocks=blocks, input_sha256=worker.digest_ids([7] * batch),
                       selector_geometry=[(128, 16, 1, 1)] * 60,
                       logits_sha256=sha256(logits.numpy().tobytes()).hexdigest(),
                       logits_dtype=str(logits.dtype), vocab_size=logits.shape[1])
            if rank == 0:
                raw["logits"] = logits
            if cfg["graph_input_proof"]:
                slots = list(range(rank + (40 if arm == "D" else 0), rank + (40 if arm == "D" else 0) + batch))
                values = dict(input_ids=[7] * batch, positions=[512] * batch, seq_lens=[513] * batch,
                              seq_lens_cpu=[513] * batch, req_pool_indices=slots, out_cache_loc=list(range(batch)))
                raw["graph_input"] = dict(bucket=batch, live_batch=batch, live_tokens=batch, live=values,
                                          staged=values, admitted_slots=slots)
            torch.save(raw, directory / f"001-raw-{rank}.pt")
        save(run / "teacher-complete.json", teacher.terminal(config, dict(
            arm=arm, batch=batch, tp_size=tp, tp8_capsule_sha256=cfg.get("tp8_capsule_sha256"))))

    evidence("B", 0)
    evidence("D", 0.0005)
    if tp == 8:
        evidence("D", 0, name="D-fixed-control")
        evidence("D", 0.0005, name="D-fixed-candidate")
        result = teacher.compare(tmp_path / "D-fixed-control", tmp_path / "D-fixed-candidate", fixed_d=True)
        assert result["passed"] and result["tp_size"] == 8 and result["comparison"] == "fixed_d"
    passed = teacher.compare(*runs)
    assert passed["passed"]
    assert passed["tp_size"] == tp and len(passed["probes"][0]["topk_per_rank"]) == tp
    if cfg["graph_input_proof"]:
        assert passed["probes"][0]["graph_input_proof_ranks"] == tp
        raw_path = runs[1] / "teacher/001-raw-3.pt"
        raw = torch.load(raw_path, weights_only=True)
        del raw["graph_input"]
        torch.save(raw, raw_path)
        with pytest.raises(ValueError, match="missing teacher Graph staging proof for rank 3"):
            teacher.compare(*runs)
    if tp == 8:
        missing = runs[1] / "teacher/terminal-7.json"
        missing.unlink()
        with pytest.raises(ValueError, match="worker rank 7"):
            teacher.compare(*runs)
        evidence("D", 0.0005)
        config_path = runs[1] / "teacher/config.json"
        save(config_path, json.loads(config_path.read_text()) | {"tp8_capsule_sha256": "b" * 64})
        with pytest.raises(ValueError, match="prefill capsule identity"):
            teacher.compare(*runs)
    evidence("D", 0.0005, order_only=True)
    order = teacher.compare(*runs)
    assert not order["passed"]
    assert order["probes"][0]["topk_per_rank"][0]["order_only_rows"] == 1
    assert order["probes"][0]["topk_per_rank"][0]["set_mismatch_rows"] == 0
    evidence("D", 0.0011, True)
    result = teacher.compare(*runs)
    assert not result["passed"]
    assert result["probes"][0]["requests_above_threshold"] == batch
    rank = result["probes"][0]["topk_per_rank"][3]
    assert rank["set_mismatch_rows"] == rank["ordered_mismatch_rows"] == rank["candidate_issues"]["duplicate_ids"] == 1
    assert rank["layers"][59]["set_mismatch_rows"] == 1
    evidence("B", 0.0003, name="repeat")
    repeat = tmp_path / "repeat"
    comparison = teacher.compare_with_repeat(runs[0], repeat, runs[1])
    assert comparison["native_repeat"]["comparison"] == "native_repeat"
    assert comparison["native_repeat"]["matched_repeat_work"]["decode_outputs"] == 512
    assert comparison["per_probe_candidate_minus_repeat"][0]["max_abs_excess"] == pytest.approx(.0008)
    assert comparison["per_probe_candidate_minus_repeat"][0]["per_rank"][3]["set_excess"] == 1
    assert not comparison["passed"]
    plan = repeat / "plan.json"
    save(plan, json.loads(plan.read_text()) | {"decode_outputs": 256})
    with pytest.raises(ValueError, match="different launch settings or decode budgets"):
        teacher.compare(runs[0], repeat, native_repeat=True)

    evidence("B", 0, historical_disagrees=True)
    evidence("D", 0, historical_disagrees=True)
    result = teacher.compare(*runs)
    assert result["passed"] and not result["timing_qualified"]
    assert result["clean_reproduction"] == dict(passed=False, mismatch_steps=1, mismatch_rows=batch, first_mismatch_step=1)
    cfg_path = runs[1] / "teacher/config.json"
    save(cfg_path, json.loads(cfg_path.read_text()) | {"batch": batch + 1})
    with pytest.raises(ValueError, match="batch differs from its sealed request rows"):
        teacher.compare(*runs)


def test_logits_diagnostics_separates_exact_tie_mismatch_from_score_drift():
    baseline = torch.tensor([[1., 1., 0.], [0., 0., 0.], [0., 2., 1.]])
    candidate = torch.tensor([[1., 1., 0.], [2., 0., 0.], [0., 1., 2.]])
    report = teacher.logits_diagnostics((baseline, candidate), ([0, 0, 1], [1, 0, 2]))
    tie, zero, drift = report["rows"]
    assert tie["native_mismatch_compatible_with_ties"] and not tie["canonical_argmax_mismatch"]
    assert tie["baseline_margin"] == tie["candidate_margin"] == 0
    assert tie["baseline_exact_max_count"] == tie["candidate_exact_max_count"] == 2
    assert zero["relative_l2"] is None and report["undefined_relative_l2_rows"] == 1
    assert drift["baseline_gap_to_candidate_sample"] == drift["candidate_gap_to_baseline_sample"] == 1
    assert report["native_top1_differences"] == 2
    assert report["canonical_argmax_mismatches"] == 1


def test_native_tp8_reference_teacher_rejects_tp4_or_wrong_capsule(tmp_path):
    capsule = "a" * 64
    ids = [29, *([9] * 512)]
    entries = [dict(rid=f"req-{i}", first=ids[0]) for i in range(32)]
    rows = [dict(meta_info=dict(id=entry["rid"]), output_ids=ids) for entry in entries]
    outputs = [dict(rid=entry["rid"], first=ids[0], count=len(ids), sha256=worker.digest_ids(ids[1:]))
               for entry in entries]
    proof = dict(arm="ref", tp_size=8, identity="native-p", tp8_capsule_sha256=capsule, outputs=outputs)
    (tmp_path / "private-client-outputs.json").write_text(json.dumps(rows))
    path = tmp_path / "complete.json"
    path.write_text(json.dumps(proof))
    _, tokens = teacher.teacher_tokens(entries, tmp_path, "native-p", 33, tp=8,
                                       capsule=capsule, native_reference=True)
    assert tokens == [ids[:34]] * 32
    with pytest.raises(ValueError, match="same-TP sealed capsule"):
        teacher.teacher_tokens(entries, tmp_path, "native-p", 33, tp=8,
                               capsule="b" * 64, native_reference=True)
    path.write_text(json.dumps(proof | {"tp_size": 4}))
    with pytest.raises(ValueError, match="same-TP sealed capsule"):
        teacher.teacher_tokens(entries, tmp_path, "native-p", 33, tp=8,
                               capsule=capsule, native_reference=True)


def test_explicit_tp8_wrapper_retains_restore_context_and_only_diagnostic_receipt(tmp_path, monkeypatch):
    from benchmarks import minimax_pd_steady as steady

    batch, capsule = 32, "a" * 64
    entries = [dict(rid=f"r{i}", length=16_384, first=9, sha=f"manifest-{i}", input_sha=f"input-{i}")
               for i in range(batch)]
    identity = steady.wave_identity(entries, 8)
    ref = tmp_path / "ref"
    ref.mkdir()
    ids = [9] * 513

    def save(path, payload):
        path.write_text(json.dumps(payload))

    save(ref / "complete.json", dict(arm="ref", tp_size=8, identity=identity, tp8_capsule_sha256=capsule,
                                    outputs=[dict(rid=e["rid"], first=9, count=513, sha256=worker.digest_ids(ids[1:]))
                                             for e in entries]))
    save(ref / "private-client-outputs.json", [dict(meta_info=dict(id=e["rid"]), output_ids=ids) for e in entries])
    out = tmp_path / "teacher-D"
    out.mkdir()
    spec = out / "wave.json"
    save(spec, entries)
    a = SimpleNamespace(arm="D", devices="0,1,2,3,4,5,6,7", reference=ref, restore_native_tp8=True,
                        execute=True, stream=False, out=out)

    def service(_cmd, env, _worker, _port):
        cfg = teacher.read(Path(env[worker.ENV]))
        assert env["MM_TP8_NATIVE_SHA"] == capsule
        assert cfg["tp8_capsule_sha256"] == capsule and cfg["tp_size"] == 8
        for rank in range(8):
            save(out / f"teacher/terminal-{rank}.json", dict(rank=rank, forwards=1, samples=1,
                                                             prompt_verified=True, clean_mismatches=[]))

    runner = SimpleNamespace(base=SimpleNamespace(service=service, save=save))

    def run(_args, harness):
        harness.base.service([], dict(MM_WAVE_SPEC=str(spec), MM_TP8_NATIVE_SHA=capsule, PYTHONPATH="base"), None, 1)
        summary = dict(arm="D", batch=batch, tp_size=8, identity=identity, tp8_capsule_sha256=capsule,
                       client_outputs_verified=True, rank_gpu_uuids=[str(i) for i in range(8)])
        steady.publish_summary(harness.base, a, out, summary, [])

    original_publish = steady.publish_summary
    monkeypatch.setattr(steady, "main", lambda: steady.run(a, runner))
    monkeypatch.setattr(steady, "run", run)
    teacher.run(ref, [1], teacher_tp8=True)
    receipt = teacher.read(out / "teacher-complete.json")
    assert receipt["same_tp8_prefill_restore_verified"] and receipt["verified_import_rank_requests"] == 256
    assert not receipt["timing_qualified"] and not (out / "complete.json").exists()
    assert steady.publish_summary is original_publish


@pytest.mark.parametrize("tp", [4, 8])
def test_budget_declaration_and_actual_rank_vote_control(tmp_path, tp):
    projection = dict(requested_projection_backend="marlin", marlin_extension_sha256="a" * 64)
    unset = teacher.declared_execution({}, projection)
    assert unset["gpu_kv_budget_bytes"] is None and unset["steady_residency_env"] is None
    env = {teacher.KV_BUDGET_ENV: "1234", "MM_STEADY_RESIDENCY": "1"}
    requested = teacher.declared_execution(env, projection)
    assert requested["gpu_kv_budget_bytes"] == 1234
    assert len(requested["worker_sha256"]) == 64
    with pytest.raises(ValueError, match="positive decimal"):
        teacher.declared_execution({teacher.KV_BUDGET_ENV: "0"}, projection)

    roots = [tmp_path / arm for arm in ("B", "D")]
    cfgs = [dict(tp_size=tp, projection=projection, execution=requested | {"steady_residency_env": mode})
            for mode in (None, "1")]
    assert teacher.verify_execution(roots, cfgs, native_repeat=False)["status"] == "not_attested"
    with pytest.raises(ValueError, match="different execution settings"):
        teacher.verify_execution(roots, cfgs, native_repeat=True)
    historical = teacher.verify_execution(roots, [cfgs[0], {"projection": projection}], native_repeat=False)
    assert historical["status"] == "not_attested" and historical["declarations"][1] is None

    available = [2000 + 100 * rank for rank in range(tp)]
    def write_log(root, target):
        lines = []
        for rank in range(tp):
            for event in (dict(event="minimax_kv_budget_profile", target_bytes=target,
                               profiled_bytes=available[rank], world_votes=[[target, row, None] for row in available]),
                          dict(event="minimax_kv_budget_config", target_bytes=target, max_total_num_tokens=398080,
                               max_running_requests=14)):
                lines.append(f"[time TP{rank}] {json.dumps(event)}\n")
        path = root / "worker/server.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(lines))

    for root in roots:
        write_log(root, 1234)
    report = teacher.verify_execution(roots, cfgs, native_repeat=False)
    assert report["status"] == "attested"
    assert report["actual"][0]["profiled_bytes_per_rank"] == available
    assert report["actual"][1]["max_total_num_tokens_per_rank"] == [398080] * tp
    wrong = [cfgs[0], cfgs[1] | {"execution": requested | {"gpu_kv_budget_bytes": 1000}}]
    with pytest.raises(ValueError, match="different execution settings or KV budgets"):
        teacher.verify_execution(roots, wrong, native_repeat=False)
    write_log(roots[1], 1000)
    with pytest.raises(ValueError, match="target differs from teacher declaration"):
        teacher.verify_execution(roots, cfgs, native_repeat=False)


def test_kv_tail_execution_requires_matching_source_attestation(tmp_path):
    from benchmarks import minimax_kv_tail_proof

    projection = dict(requested_projection_backend="bf16", marlin_extension_sha256=None)
    plain = teacher.declared_execution({}, projection)
    assert "kv_tail_helper_sha256" not in plain
    execution = teacher.declared_execution({}, projection, kv_tail_proof=True)
    wanted = sha256(Path(minimax_kv_tail_proof.__file__).read_bytes()).hexdigest()
    assert execution["kv_tail_helper_sha256"] == wanted
    left = dict(projection=projection, execution=execution, graph_input_proof=True, kv_tail_proof=True)
    roots = [tmp_path / role for role in ("B", "D")]
    assert teacher.verify_execution(roots, [left, left], native_repeat=False)["declarations"][1] == execution
    for wrong in (None, plain, execution | {"kv_tail_helper_sha256": ""},
                  execution | {"kv_tail_helper_sha256": "Z" * 64},
                  execution | {"kv_tail_helper_sha256": "f" * 64}):
        with pytest.raises(ValueError, match="same attested helper source SHA-256"):
            teacher.verify_execution(roots, [left, left | {"execution": wrong}], native_repeat=False)
    legacy = dict(projection=projection)
    assert teacher.verify_execution(roots, [legacy, legacy], native_repeat=False)["status"] == "not_attested"


def test_native_topk_rejects_bad_width_count_padding_and_forced_pages():
    lengths = [4096] * 32  # 33 visible blocks at D1, 16 valid TopK positions.
    geometry = [(128, 16, 1, 1)] * 60
    a = torch.tensor(list(range(15)) + [32]).repeat(60, 32, 1)
    b = a.clone()
    b[0, 0, :3] = torch.tensor([-1, 1, -2])
    b[0, 1, -1] = 15
    issues = teacher.compare_topk(a, b, lengths, 1, geometry)["candidate_issues"]
    assert issues == dict(illegal_ids=1, duplicate_ids=0, non_padding_after_padding=14,
                          wrong_valid_count_rows=1, missing_forced_ids=2)
    with pytest.raises(ValueError, match="shape mismatch"):
        teacher.compare_topk(a[:, :, :-1], b[:, :, :-1], lengths, 1, geometry)


def test_force_through_sparse_probes_without_intermediate_artifacts(monkeypatch, tmp_path):
    cfg = dict(arm="D", batch=32, out=str(tmp_path), probes=[1, 3], tokens=[[1, 2, 3, 4]] * 32)
    monkeypatch.setattr(worker, "config", lambda: cfg)
    monkeypatch.setattr(worker, "sampled", 0)
    monkeypatch.setattr(worker, "clean_mismatches", [])
    monkeypatch.setattr(worker, "prompt_verified", True)
    monkeypatch.setattr(worker, "ordinal", lambda batch: batch)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    for step in (1, 2, 3):
        monkeypatch.setattr(worker, "forwarded", step)
        assert worker.force(step, torch.zeros(32, dtype=torch.long)).tolist() == [step + 1] * 32
    assert {path.name for path in tmp_path.iterdir()} == {
        "001-natural-0.json", "003-natural-0.json", "terminal-0.json"}


def test_off_probe_clean_mismatch_preserves_model_logits_and_forces_next_token(monkeypatch, tmp_path):
    cfg = dict(arm="B", batch=32, out=str(tmp_path), probes=[1, 3], tokens=[[1, 2, 3, 4]] * 32)
    for name, value in dict(config=lambda: cfg, sampled=0, forwarded=0, pending_logits=None,
                            clean_mismatches=[], prompt_verified=True, ordinal=lambda b: b.step,
                            selector_geometry={i: (128, 16, 1, 1) for i in range(60)},
                            snapshots={}).items():
        monkeypatch.setattr(worker, name, value)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)

    def forward(_, batch):
        for i in range(60):
            worker.capture_topk(i, torch.full((1, 32, 16), batch.step, dtype=torch.int32))
        logits = torch.zeros((32, 8))
        logits[:, batch.step + 1] = 5
        if batch.step == 2:
            logits[31, 7] = 6
        return SimpleNamespace(can_run_graph=True, logits_output=SimpleNamespace(next_token_logits=logits))

    wrapped = worker.watch(forward)
    runner = SimpleNamespace(model_config=SimpleNamespace(vocab_size=8))
    for step in (1, 2, 3):
        batch = SimpleNamespace(step=step, input_ids=torch.full((32,), step))
        logits = wrapped(runner, batch).logits_output.next_token_logits
        sampled = logits.argmax(-1)
        logits.fill_(-99)  # Simulate in-place changes after the original forward.
        assert worker.force(batch, sampled).tolist() == [step + 1] * 32

    first = json.loads((tmp_path / "first-clean-mismatch-0.json").read_text())
    assert first["step"] == 2 and first["rows"] == [31] and first["native"][-1] == 7
    evidence = torch.load(tmp_path / first["raw"], weights_only=True)
    assert evidence["logits"][31, 7].item() == 6
    assert evidence["blocks"].unique().item() == 2
    assert json.loads((tmp_path / "terminal-0.json").read_text())["clean_mismatches"] == [{"step": 2, "rows": [31]}]


def test_graph_layer_snapshot_does_not_alias_shared_indices(monkeypatch):
    monkeypatch.setattr(worker, "snapshots", {})
    shared = torch.zeros((1, 32, 16), dtype=torch.int32)
    worker.capture_topk(0, shared)
    shared.fill_(4)
    worker.capture_topk(1, shared)
    shared.fill_(7)
    assert worker.snapshots[0].unique().item() == 0
    assert worker.snapshots[1].unique().item() == 4
