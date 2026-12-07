import json
import pytest
import sys
from types import ModuleType, SimpleNamespace

from benchmarks import minimax_kv_tail_proof as proof
from benchmarks.minimax_kv_tail_proof import expected_previous_records


def test_previous_generated_row_uses_actual_prompt_length():
    assert expected_previous_records([24931, 29054], 2) == [24931, 29054]
    assert expected_previous_records([24931, 29054], 128) == [25057, 29180]


@pytest.mark.parametrize("lengths, step", [([20], 1), ([], 2), ([0], 2), ([20.0], 2)])
def test_no_prefill_tail_or_invalid_sequence_is_inferred(lengths, step):
    with pytest.raises(ValueError):
        expected_previous_records(lengths, step)


def fixture(monkeypatch, tmp_path, *, elastic=False):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(proof, "_placement", None)
    monkeypatch.setattr(proof, "_journals", {})
    parts = [[(torch.arange(64, dtype=torch.bfloat16) + layer + part).view(64, 1, 1).expand(
        -1, 1, 128).contiguous() for layer in range(60)] for part in range(2)]
    hosts = [[torch.full((32, 1, 128), -99, dtype=torch.bfloat16) for _ in range(60)] for _ in range(2)]
    for part, source in zip(hosts, parts, strict=True):
        for dst, src in zip(part, source, strict=True):
            dst[[3, 21]] = src[[2, 5]]
    c = SimpleNamespace(is_m3_hisparse=True, compress_ratio=1, device_buffer_size=2,
                        _has_pending_backup=False,
                        req_to_host_pool=torch.arange(32).view(2, 16),
                        req_to_host_pool_allocated_len=torch.tensor([16, 16]),
                        req_to_device_buffer=torch.arange(6).view(2, 3),
                        req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(32).view(2, 16)),
                        mem_pool_host=SimpleNamespace(k_buffer=hosts[0], v_buffer=hosts[1]),
                        mem_pool_device=SimpleNamespace(start_layer=0, k_buffer=parts[0], v_buffer=parts[1]))
    batch = SimpleNamespace(req_pool_indices=torch.tensor([0, 1]), seq_lens=torch.tensor([5, 7]))
    cfg = dict(kv_tail_proof=True, graph_input_proof=True, batch=2, lengths=[3, 5],
               probes=[2], arm="D" if elastic else "B", out=str(tmp_path))
    mod = ModuleType("runtime.elastic_device")
    mod._STATE = None
    if elastic:
        modes = [0] * 40 + [1] * 20
        kv = SimpleNamespace(c=c, mode=modes, written=list(modes), layers=tuple(range(60)),
                             hot_offset=[16] * 60,
                             rows=SimpleNamespace(kind="mha", k=parts[0], v=parts[1]))
        mod._STATE = dict(runtime=SimpleNamespace(kv=kv))
        # Stale resident host contents must not be presented as failed D2H.
        for part in hosts:
            for layer in range(40, 60):
                part[layer].fill_(-99)
    monkeypatch.setitem(sys.modules, "runtime.elastic_device", mod)
    proof.observe_first_decode(c, cfg)
    return torch, c, batch, cfg


def test_native_previous_source_matches_all_host_rows(monkeypatch, tmp_path):
    torch, c, batch, cfg = fixture(monkeypatch, tmp_path)
    result = proof.snapshot_tail(c, batch, 2, cfg)
    assert result["checked_layers"] == list(range(60))
    assert result["source"].shape == (2, 60, 2, 1, 128)
    assert bool(result["byte_equal"].all())


def test_elastic_resident_source_is_logical_and_host_not_claimed(monkeypatch, tmp_path):
    torch, c, batch, cfg = fixture(monkeypatch, tmp_path, elastic=True)
    result = proof.snapshot_tail(c, batch, 2, cfg)
    assert result["checked_layers"] == list(range(40))
    assert result["source"][0, 40, :, 0, 0].tolist() == [59, 77]
    assert result["backed"].shape == (2, 40, 2, 1, 128)


def test_corrupt_transport_saves_private_witness_and_fails(monkeypatch, tmp_path):
    torch, c, batch, cfg = fixture(monkeypatch, tmp_path)
    c.mem_pool_host.k_buffer[2][3, 0, 0] += 1
    with pytest.raises(ValueError, match="pinned host KV differs"):
        proof.snapshot_tail(c, batch, 2, cfg)
    assert (tmp_path / "tail-backup-failure-002-0.pt").exists()


def test_nonprobe_journals_source_without_full_probe(monkeypatch, tmp_path):
    torch, c, batch, cfg = fixture(monkeypatch, tmp_path)
    cfg["probes"] = [3]
    assert proof.snapshot_tail(c, batch, 2, cfg) is None
    assert not list(tmp_path.glob("*.pt"))
    assert (tmp_path / "tail-sources-0.bin").stat().st_size == 2 * 60 * 2 * 1 * 128 * 2
    record = json.loads((tmp_path / "tail-sources-0.jsonl").read_text())
    assert record["step"] == 2 and record["offset"] == 0 and record["host_equals_own_source"]


def test_journal_rejects_duplicate_decode_step_without_overwrite(monkeypatch, tmp_path):
    torch, c, batch, cfg = fixture(monkeypatch, tmp_path)
    proof.snapshot_tail(c, batch, 2, cfg)
    path = tmp_path / "tail-sources-0.bin"
    original = path.read_bytes()
    with pytest.raises(ValueError, match="consecutive decode steps"):
        proof.snapshot_tail(c, batch, 2, cfg)
    assert path.read_bytes() == original


def test_d1_placement_detects_first_transition_even_if_written_was_reset(monkeypatch, tmp_path):
    _, c, batch, cfg = fixture(monkeypatch, tmp_path, elastic=True)
    kv = sys.modules["runtime.elastic_device"]._STATE["runtime"].kv
    kv.mode[40] = 0
    kv.written = list(kv.mode)  # eager_backup can reset this before the proof runs.
    with pytest.raises(ValueError, match="steady placement from D1"):
        proof.snapshot_tail(c, batch, 2, cfg)
    assert not list(tmp_path.iterdir())


def test_outstanding_backup_is_rejected_before_reading_source(monkeypatch, tmp_path):
    _, c, batch, cfg = fixture(monkeypatch, tmp_path)
    c._has_pending_backup = True
    with pytest.raises(ValueError, match="before ModelRunner installed the backup fence"):
        proof.snapshot_tail(c, batch, 2, cfg)


def test_journal_verifier_requires_all_chunks_and_exact_payload(monkeypatch, tmp_path):
    _, c, batch, cfg = fixture(monkeypatch, tmp_path)
    proof.snapshot_tail(c, batch, 2, cfg)
    selected = proof.validate_source_journal(tmp_path, 0, cfg, 2)
    assert list(selected) == [2]
    assert selected[2]["resident_host_not_compared"]
    with pytest.raises(ValueError, match="incomplete KV tail source journal"):
        proof.validate_source_journal(tmp_path, 0, cfg, 3)
    data = tmp_path / "tail-sources-0.bin"
    original = data.read_bytes()
    data.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="invalid KV tail source journal payload"):
        proof.validate_source_journal(tmp_path, 0, cfg, 2)
    data.write_bytes(original + b"\0")
    with pytest.raises(ValueError, match="trailing data"):
        proof.validate_source_journal(tmp_path, 0, cfg, 2)
