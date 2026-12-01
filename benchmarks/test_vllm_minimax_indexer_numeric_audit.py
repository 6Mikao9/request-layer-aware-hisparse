import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from benchmarks import vllm_minimax_indexer_numeric_audit as audit


def test_forced_and_unwritten_scores_excluded():
    query = np.array([[[3, 4, np.nan, np.inf]]])
    score = np.array([[[1e30, 1.5, np.nan, 1e29, np.inf]]])
    selected = np.array([[[3, 1, -1]]])
    row, = audit.summarize(query, score, [500], selected, actual_batch=1,
                           init_blocks=1, local_blocks=1)
    assert row["query"]["finite_l2"] == 5
    assert row["query"]["posinf"] == 1
    assert row["nonforced_score"] == dict(count=2, finite=1, nan=1, posinf=0,
                                          neginf=0, min=1.5, max=1.5, finite_l2=1.5,
                                          distinct=1, largest_finite_tie=1)
    assert row["valid_selected"] == 2
    json.dumps(row, allow_nan=False)


def test_real_hook_snapshots_shared_buffers_before_overwrite(monkeypatch, tmp_path):
    scores = torch.empty((1, 1, 4))
    selected = torch.empty((1, 1, 2), dtype=torch.int32)
    lengths = torch.tensor([512])
    table = torch.arange(8).view(1, 8)[:, ::2]
    cache = torch.empty((12, 2, 128))[:, 1:, :].transpose(1, 2)
    ops = NS(minimax_m3_index_decode_score=lambda q, *args, **kw: scores.fill_(q.item()))

    class FakeIndexer:
        def __init__(self, layer):
            self.index_cache = NS(prefix=f"model.layers.{layer}.attn.index_cache")

        def forward(self, query):
            score = ops.minimax_m3_index_decode_score(
                query, cache, table, lengths, 512, 1, 1, 1, 1, 1
            )
            selected.fill_(int(score[0, 0, 0]))
            return selected, None

    module = NS(MiniMaxM3IndexerTritonImpl=FakeIndexer)
    assert audit.install(indexer_module=module, ops_module=ops) is None
    monkeypatch.setenv(audit.ENV, "1")
    recorder = audit.install(layers=(0, 15), indexer_module=module, ops_module=ops)
    q = torch.ones((1, 1, 1), dtype=torch.bfloat16)
    FakeIndexer(0).forward(q)
    FakeIndexer(15).forward(q.fill_(2))
    scores.fill_(float("nan"))
    selected.fill_(-1)
    table.fill_(-1)
    path = tmp_path / "private.npz"
    result = recorder.read(ordinal=1, rank=1, captured_batch=1, actual_batch=1,
                           private_npz=path, expected_lengths=[512])
    assert result["layers"][0][0]["nonforced_score"]["min"] == 1
    assert result["layers"][15][0]["query"]["min"] == 2
    assert result["cross_layer"][0]["distinct_layer_selections"] == 2
    layouts = result["score_operand_layouts"][15]
    assert layouts["cache"]["data_ptr"] == cache.data_ptr()
    assert layouts["cache"]["storage_offset"] == cache.storage_offset()
    assert layouts["cache"]["stride"] == list(cache.stride())
    assert layouts["block_table"]["stride"] == list(table.stride())
    with np.load(path) as private:
        assert private["layer-0-block_table"].tolist() == [[0, 2, 4, 6]]
    json.dumps(result, allow_nan=False)


def test_eager_and_graph_dispatch_snapshots_require_live_operands():
    recorder = audit.IndexerAudit((0,))
    cache = torch.empty((9, 128, 2))
    for batch, length in ((1, 512), (2, 640)):
        recorder.capture_score(0, torch.ones(batch, 1, 2), torch.ones(1, batch, 8),
                               torch.full((batch,), length), cache,
                               torch.arange(8).repeat(batch, 1), init_blocks=1, local_blocks=1)
        recorder.capture_selection(0, torch.full((1, batch, 2), batch))
    common = dict(rank=0, actual_batch=1, private_npz=None)
    eager = recorder.read_dispatch(ordinal=1, buckets=[], expected_lengths=[512],
                                   expected_selected={0: [[1, 1]]}, **common)
    assert eager["execution_mode"] == "no_full_graph_replay_observed"
    assert eager["graph_bucket"] is None
    graph = recorder.read_dispatch(ordinal=2, buckets=[2], expected_lengths=[640],
                                   expected_selected={0: [[2, 2]]}, **common)
    assert graph["execution_mode"] == "full_graph_replay"
    assert graph["captured_batch"] == 2
    with pytest.raises(ValueError, match="live resolver selection"):
        recorder.read_dispatch(ordinal=2, buckets=[2], expected_lengths=[640],
                               expected_selected={0: [[3, 3]]}, **common)


def test_same_batch_different_warmup_geometry_keeps_independent_snapshots():
    recorder = audit.IndexerAudit((0,))
    cache = torch.empty((20, 128, 2))
    for seq_len, width, value in ((512, 8, 1), (640, 16, 2)):
        recorder.capture_score(0, torch.ones(1, 1, 2), torch.full((1, 1, width), float(value)),
                               torch.tensor([seq_len]), cache, torch.arange(width).view(1, width),
                               init_blocks=1, local_blocks=1)
        recorder.capture_selection(0, torch.full((1, 1, 2), value))
    for seq_len, width, value in ((512, 8, 1), (640, 16, 2)):
        result = recorder.read_dispatch(ordinal=1, rank=0, buckets=[], actual_batch=1, private_npz=None,
                                        expected_lengths=[seq_len], expected_selected={0: [[value, value]]})
        assert result["score_operand_layouts"][0]["score"]["shape"] == [1, 1, width]
        assert result["layers"][0][0]["nonforced_score"]["min"] == value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA Graph device")
def test_cuda_graph_and_eager_same_batch_keep_live_sources():
    recorder = audit.IndexerAudit((0,))
    cache = torch.empty((20, 128, 2), device="cuda")

    def inputs(width, length, value):
        return (torch.ones(1, 1, 2, device="cuda"),
                torch.full((1, 1, width), float(value), device="cuda"),
                torch.tensor([length], device="cuda"),
                torch.arange(width, device="cuda").view(1, width),
                torch.full((1, 1, 2), value, device="cuda"))

    def record(operands):
        query, scores, lengths, table, selected = operands
        recorder.capture_score(0, query, scores, lengths, cache, table,
                               init_blocks=1, local_blocks=1)
        recorder.capture_selection(0, selected)

    graph_inputs = inputs(16, 512, 1)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        record(graph_inputs)
    eager_inputs = inputs(8, 640, 2)
    record(eager_inputs)

    common = dict(rank=0, actual_batch=1, private_npz=None)
    eager = recorder.read_dispatch(ordinal=1, buckets=[], expected_lengths=[640],
                                   expected_selected={0: [[2, 2]]}, **common)
    assert eager["score_snapshot_modes"] == {0: "eager"}
    assert eager["score_operand_layouts"][0]["score"]["data_ptr"] == eager_inputs[1].data_ptr()
    assert eager["layers"][0][0]["nonforced_score"]["min"] == 2

    # Same geometry as Graph operands, but the eager sources must not replace
    # the Graph's data pointer metadata. Replay writes a newly visible length.
    record(inputs(16, 768, 3))
    graph_inputs[1].fill_(3)
    graph_inputs[2].fill_(768)
    graph_inputs[4].fill_(3)
    graph.replay()
    replayed = recorder.read_dispatch(ordinal=2, buckets=[1], expected_lengths=[768],
                                      expected_selected={0: [[3, 3]]}, **common)
    assert replayed["score_snapshot_modes"] == {0: "graph_capture"}
    assert replayed["score_operand_layouts"][0]["score"]["data_ptr"] == graph_inputs[1].data_ptr()
    assert replayed["layers"][0][0]["nonforced_score"]["min"] == 3
