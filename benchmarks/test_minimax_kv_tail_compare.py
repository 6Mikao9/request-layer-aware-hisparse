from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import minimax_kv_tail_compare as audit
from benchmarks import minimax_tp4_teacher as teacher
from benchmarks.minimax_kv_tail_proof import source_shape


def fake_run(root, tp, arm, *, mutate=None):
    batch, steps = 2, 4
    directory = root / "teacher"
    directory.mkdir(parents=True)
    capsule = "c" * 64 if tp == 8 else None
    execution = dict(worker_sha256="1" * 64, kv_tail_helper_sha256="2" * 64,
                     gpu_kv_budget_bytes=None, projection={}, steady_residency_env=None)
    cfg = dict(out=str(directory), rids=["private-rid-alpha", "private-rid-beta"], lengths=[20, 22],
               input_sha=["private-input-one", "private-input-two"], tokens=[[17] * 5, [19] * 5],
               batch=batch, tp_size=tp, tp8_capsule_sha256=capsule, identity="private-wave", projection={},
               reference_config="private-reference", graph_input_proof=True, kv_tail_proof=True,
               probes=[1, steps], execution=execution, arm=arm)
    (directory / "config.json").write_text(json.dumps(cfg))
    modes = [0] * 60 if arm == "B" else [0] * 40 + [1] * 20
    for rank in range(tp):
        receipt = dict(rank=rank, forwards=steps, samples=steps, prompt_verified=True,
                       clean_mismatches=[], kv_tail_checked_steps=steps - 1)
        (directory / f"terminal-{rank}.json").write_text(json.dumps(receipt))
        if arm == "B":
            for step in cfg["probes"]:
                (directory / f"{step:03}-natural-{rank}.json").write_text("[17,19]")
        data_path = directory / f"tail-sources-{rank}.bin"
        meta_path = directory / f"tail-sources-{rank}.jsonl"
        offset = 0
        with data_path.open("wb") as data, meta_path.open("w") as meta:
            for step in range(2, steps + 1):
                bits = np.zeros(source_shape(batch), dtype="<u2")
                if mutate is not None:
                    mutate(step, rank, bits)
                payload = bits.tobytes()
                record = dict(step=step, rank=rank, offset=offset, nbytes=len(payload), shape=list(bits.shape),
                              dtype="torch.bfloat16", sha256=sha256(payload).hexdigest(), modes=modes,
                              checked_layers=[i for i, mode in enumerate(modes) if mode == 0],
                              records=[length + step - 2 for length in cfg["lengths"]],
                              request_slots=[5, 7] if arm == "B" else [13, 19], host_indices=[15, 22],
                              host_equals_own_source=True, resident_host_not_compared=True)
                data.write(payload)
                meta.write(json.dumps(record) + "\n")
                offset += len(payload)
    steady = dict(arm=arm, batch=batch, tp_size=tp, tp8_capsule_sha256=capsule)
    (root / "teacher-complete.json").write_text(json.dumps(teacher.terminal(cfg, steady)))
    return root


@pytest.mark.parametrize("tp", [4, 8])
def test_journal_comparison_reports_earliest_private_coordinate_and_aggregates(monkeypatch, tmp_path, tp):
    # Keep fixture small while exercising all real rank and layer boundaries.
    monkeypatch.setattr(teacher, "forced_steps", lambda _: 4)
    source = fake_run(tmp_path / "left", tp, "B")

    def mutation(step, rank, bits):
        if (step, rank) == (3, 0):
            bits[0, 0, 0, 0, 0] = 0x7f80  # infinity, excluded from finite error
        if (step, rank) == (2, tp - 1):
            bits[1, 9, 1, 0, 11] = 0x3f80  # +1.0, differs in both bytes

    candidate = fake_run(tmp_path / "right", tp, "D", mutate=mutation)
    report = audit.compare(source, candidate)
    assert report["tp_size"] == tp and report["compared_steps"] == 3
    first = report["earliest_byte_mismatch"]
    assert (first["snapshot_d"], first["generated_d"], first["layer"], first["rank"], first["packed_request_index"]) == (
        2, 1, 9, tp - 1, 1)
    assert first["differing_bytes"] == 2 and first["max_abs"] == 1 and first["rms"] == .0625
    assert report["by_layer"][0]["candidate_nonfinite"] == 1
    assert report["by_layer"][0]["nonfinite_mask_mismatches"] == 1
    assert report["by_layer"][0]["max_abs"] == 0
    assert report["by_layer"][9]["changed_request_rows"] == 1
    assert report["by_snapshot"][2]["differing_bytes"] == 0
    assert "private-" not in json.dumps(report, allow_nan=False)


def test_journal_comparison_rejects_unattested_pair_and_corrupt_payload(monkeypatch, tmp_path):
    monkeypatch.setattr(teacher, "forced_steps", lambda _: 4)
    source = fake_run(tmp_path / "left", 4, "B")
    candidate = fake_run(tmp_path / "right", 4, "D")
    assert audit.compare(source, candidate)["earliest_byte_mismatch"] is None

    config_path = candidate / "teacher/config.json"
    original = config_path.read_text()
    cfg = json.loads(original)
    cfg["execution"]["kv_tail_helper_sha256"] = "a" * 64
    config_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="same attested helper source SHA-256"):
        audit.compare(source, candidate)
    cfg = json.loads(original)
    cfg["tokens"][0][-2] = 99
    config_path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="same-prefix teacher identity"):
        audit.compare(source, candidate)
    config_path.write_text(original)
    binary = candidate / "teacher/tail-sources-3.bin"
    payload = binary.read_bytes()
    binary.write_bytes(payload[:-1])
    with pytest.raises(ValueError, match="invalid KV tail source journal payload"):
        audit.compare(source, candidate)
