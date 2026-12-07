import pytest

from benchmarks.dsv4_pd_arm import make


@pytest.mark.parametrize("mode", ["smooth", "steady"])
def test_resolved_checkpoint_only_moves_c4(mode):
    ratios = [128 if i % 2 else 4 for i in range(43)]
    cfg, summary = make(
        {"num_hidden_layers": 43, "compress_ratios": ratios}, mode, 2, True
    )
    assert set(summary["c4_hot"]) == {36, 42, 28, 4, 30, 6, 8, 18}
    assert set(summary["c4_resident"]) | set(summary["c4_hot"]) == set(range(0, 43, 2))
    assert set(summary["c128_device"]) == set(range(1, 43, 2))
    assert cfg["controller"]["min_level"] == cfg["controller"]["max_level"] == 2
    assert cfg["memory"]["precapture_levels"] == [2]
    ratios[36] = 128
    with pytest.raises(ValueError, match="not offloadable"):
        make({"num_hidden_layers": 43, "compress_ratios": ratios}, mode, 2, True)
