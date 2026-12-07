import json

import pytest

from runtime import cuda_elastic_resident_ingress_gate as ingress


def test_both_slot_generations_have_shuffled_pages_tail_and_guards():
    generations = [ingress.row_maps(generation) for generation in range(2)]
    for src, dst in generations:
        for rows in (src, dst):
            assert len(rows) == len(set(rows)) == 2 * ingress.PAGE + ingress.TAIL
            pages = rows[::ingress.PAGE]
            assert pages != sorted(pages)
            for first, size in zip(pages, (ingress.PAGE, ingress.PAGE, ingress.TAIL)):
                assert first % ingress.PAGE == 0
                assert set(range(first, first + size)) <= set(rows)
            assert pages[-1] + ingress.TAIL not in rows
        assert src != dst
        for layer in ingress.RESIDENT:
            assert 0 < min(dst) + ingress.OFFSETS[layer]
            assert max(dst) + ingress.OFFSETS[layer] < ingress.CAPACITY - 1
    old, new = (set(dst) for _, dst in generations)
    assert old & new and old - new and new - old


def test_oracle_distinguishes_rows_generations_parts_and_layers():
    torch = pytest.importorskip("torch")
    first = ingress.pattern(torch, 0, 0, 0)
    assert len(first.unique(dim=0)) == len(first)
    for generation, part, layer in ((1, 0, 0), (0, 1, 0), (0, 0, 2)):
        changed = ingress.pattern(torch, generation, part, layer)
        with pytest.raises(AssertionError, match="graph byte mismatch"):
            ingress.verify_bytes(torch, changed, first, phase="graph",
                                 quota=8, generation=generation, part=part, layer=layer)


def test_cli_validates_quota_before_calling_cuda(monkeypatch, capsys):
    monkeypatch.setattr(ingress, "gate", lambda quotas: dict(quotas=quotas))
    ingress.main([])
    assert json.loads(capsys.readouterr().out) == {"quotas": [2, 8, 16]}
    ingress.main(["--quota", "16", "--quota", "2"])
    assert json.loads(capsys.readouterr().out) == {"quotas": [16, 2]}
    with pytest.raises(SystemExit) as rejected:
        ingress.main(["--quota", "4"])
    assert rejected.value.code == 2
