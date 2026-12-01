import json
from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks.minimax_tp8_teacher import changed, metrics
from benchmarks import minimax_tp8_teacher_worker as worker


def test_small_margin_crossing_and_wrong_large_margin_preserved():
    a = torch.tensor([[2.001, 2.0, 0.0], [11.0, 0.0, -5.0]])
    b = torch.tensor([[2.0, 2.001, 0.0], [0.0, 11.0, -5.0]])
    m = metrics(a, b)
    assert m[0]["base_margin"] < 0.002 and m[0]["candidate_top2"][0] == 1
    assert m[1]["base_margin"] == 11 and m[1]["max_abs"] == 11
    assert metrics(a, a)[0]["rms"] == 0


def test_order_and_valid_set():
    a = torch.tensor([[[0, 1, 2, -1]]] * 60)
    b = a.clone()
    b[0, 0] = torch.tensor([2, 0, 1, -1])  # order only
    b[1, 0] = torch.tensor([0, 2, -1, -1])
    assert changed(a, b, [256], 1) == [[0, 0, 0, 0], [1, 0, 1, 0]]


def test_force_keeps_original_argmax_and_rejects_wrong_actual_batch(
    tmp_path, monkeypatch
):
    rids = list("abcdefgh")
    cfg = dict(rids=rids, lengths=[3] * 8, tokens=[[12, 24, 30]] * 8, out=str(tmp_path))
    monkeypatch.setattr(worker, "config", lambda: cfg)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    b = NS(
        rids=rids,
        forward_mode=NS(is_decode=lambda: True),
        batch_size=8,
        seq_lens=torch.tensor([4] * 8),
    )
    original = torch.tensor([26] * 8)
    forced = worker.force(b, original)
    assert forced.tolist() == [24] * 8 and original.tolist() == [26] * 8
    assert json.loads((tmp_path / "001-natural-0.json").read_bytes()) == [26] * 8
    b.rids = rids[::-1]
    with pytest.raises(ValueError, match="ordered"):
        worker.force(b, original)


def test_real_gate_checks_consumed_prefix(monkeypatch):
    cfg = dict(rids=list("abcdefgh"), lengths=[3] * 8, tokens=[[6, 4]] * 8)
    monkeypatch.setattr(worker, "config", lambda: cfg)
    b = NS(
        rids=cfg["rids"],
        forward_mode=NS(is_decode=lambda: True),
        batch_size=8,
        seq_lens=torch.tensor([4] * 8),
        input_ids=torch.tensor([7] * 8),
    )
    with pytest.raises(ValueError, match="exact teacher"):
        worker.watch(lambda *a: None)(None, b)


def test_two_run_native_import_comparison_and_rank_disagreement(tmp_path):
    from benchmarks.minimax_tp8_native_logits import compare

    def dump(p, obj):
        p.write_text(json.dumps(obj))

    l, r = tmp_path / "native", tmp_path / "import"
    left, right = l / "teacher-native", r / "teacher"
    for p in (left, right):
        p.mkdir(parents=True)
    ids = list("abcdefgh")
    tokens = [[0] * 513 for _ in ids]
    c = dict(rids=ids, probes=[1], lengths=[128] * 8)
    dump(left / "config.json", dict(c, passive=True))
    dump(right / "config.json", dict(c, arm="A", tokens=tokens, capsule="k"))
    dump(
        l / "complete.json",
        dict(reference_kind="diagnostic_fixed_native_tp8", tp8_capsule_sha256="k"),
    )
    dump(
        r / "teacher-complete.json",
        dict(arm="A", capsule="k", steps=512, diagnostic_only=True),
    )
    dump(
        l / "private-client-outputs.json",
        [dict(meta_info=dict(id=i), output_ids=t) for i, t in zip(ids, tokens)],
    )
    for p in (left, right):
        for rank in range(8):
            dump(
                p / f"terminal-{rank}.json", dict(rank=rank, forwards=512, samples=512)
            )
            dump(p / f"001-natural-{rank}.json", [0] * 8)
            d = dict(
                step=1,
                rank=rank,
                blocks=torch.ones(60, 8, 16, dtype=torch.int32),
                logits_sha256="x",
                logits_dtype="torch.float32",
            )
            if rank == 0:
                d["logits"] = torch.tensor([[1.0, 0.0]] * 8)
            torch.save(d, p / f"001-raw-{rank}.pt")
    compare(l, r, tmp_path / "ok")
    assert json.loads((tmp_path / "ok").read_text())["changed_sparse_rows"] == []
    path = right / "001-raw-3.pt"
    d = torch.load(path, weights_only=True)
    d["logits_sha256"] = "mismatch"
    torch.save(d, path)
    with pytest.raises(ValueError, match="inconsistent TP"):
        compare(l, r, tmp_path / "invalid")
