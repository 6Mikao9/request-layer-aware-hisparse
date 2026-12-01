import numpy as np
import pytest
import torch

from benchmarks.minimax_sgl_miss_audit import GraphSnapshot, summarize


def test_token_granularity_partial_tail_short_fast_path_and_duplicates():
    result = summarize(
        [[1, 1, 2, -1, 3], [0, 1, -1]],
        [9, 4],
        [[4, 6, -1, -1, -1, -1, -1, -1], [-1] * 8],
        hot_size=8, block_size=4,
    )
    assert result == dict(
        requests=2, selected_valid_rows=13, duplicate_selected_rows=4,
        short_path_requests=1, duplicate_hot_rows=0, newest_hits=1,
        hot_hits=2, token_misses=6, nominal_h2d_bytes=3072,
    )


def test_inconsistent_hot_state_is_refused():
    with pytest.raises(ValueError, match="unique hot-token"):
        summarize([[1]], [9], [[4, 4]], hot_size=2, block_size=2)


def test_short_path_uses_physical_hot_size():
    result = summarize([[0]], [4], [[-1, -1]], hot_size=2, physical_hot_size=4, block_size=2)
    assert result["short_path_requests"] == 1
    assert result["token_misses"] == 0


def test_snapshot_uses_pool_indices_and_copies_before_swap(tmp_path):
    snapshot = GraphSnapshot(layers=[10, 11], batch_size=3, topk_blocks=2, hot_size=4,
                             device="cpu", block_size=2)
    topk = torch.tensor([[2, 3], [1, -1], [-1, -1]], dtype=torch.int32)
    lengths = torch.tensor([8, 6, 0])
    slots = torch.tensor([2, 0, -1], dtype=torch.int32)
    tokens = torch.tensor([[2, -1, -1, -1, 5], [-1] * 5, [4, 5, -1, -1, 7]],
                          dtype=torch.int32)
    snapshot.capture(10, topk, lengths, slots, tokens)
    tokens.fill_(-1)
    topk.fill_(-1)
    private = tmp_path / "private.npz"
    result = snapshot.read(ordinal=96, rank=1, num_real_reqs=2,
                           offloaded_layers=[10], private_npz=private)
    assert result["token_misses"] == 2
    assert result["nominal_h2d_bytes"] == 1024
    assert result["timing_qualified"] is False
    assert result["layers"][1]["token_misses"] == 0
    assert "pre_tokens" not in str(result)
    with np.load(private) as raw:
        assert raw["layer_10_pre_tokens"].tolist() == [[4, 5, -1, -1], [2, -1, -1, -1]]
    with pytest.raises(ValueError, match="no captured snapshot"):
        snapshot.read(ordinal=96, rank=1, num_real_reqs=2, offloaded_layers=[11])
