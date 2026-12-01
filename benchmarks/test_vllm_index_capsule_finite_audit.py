import numpy as np
import pytest

from benchmarks.vllm_index_capsule_finite_audit import index_stats


def test_bf16_capsule_aggregate_counts_bad_values_and_duplicate_rows():
    x = np.zeros((3, 128), dtype=np.float32)
    x[2, :3] = [-2, 1, np.nan]
    bits = (x.view(np.uint32) >> 16).astype("<u2").tobytes()
    stats = index_stats(bits, 3)
    assert stats["finite_values"] == 383
    assert stats["nonfinite_values"] == 1
    assert stats["finite_nonzero_values"] == 2
    assert stats["finite_absmax"] == 2.0
    assert stats["distinct_stored_vectors"] == 2
    assert stats["finite_std"] == pytest.approx(x[np.isfinite(x)].astype(np.float64).std())
    with pytest.raises(ValueError, match="BF16"):
        index_stats(bits, 2)
