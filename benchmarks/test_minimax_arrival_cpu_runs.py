import pytest
import torch

from benchmarks.minimax_arrival_cpu_runs import plan_cpu_main_copy, try_copy_cpu_main


def plan(values, *, limit=8):
    return plan_cpu_main_copy(torch.tensor(values), target_rows=16, max_runs=limit)


@pytest.mark.parametrize("indices", [
    [4],
    [4, 5, 6, 7],
    [4, 5, 6, 10, 11, 1, 2],
    [4, 5, 2, 3],
    [3, 2, 1],
])
def test_preserves_order_bytes_guard_rows_and_source_across_layers(indices):
    copy_plan = plan(indices)
    rows = torch.tensor(indices)
    for layer in range(3):
        src = ((torch.arange(len(rows) * 128) % 113) + layer * 7).to(
            torch.bfloat16).view(len(rows), 1, 128)
        src_before = src.clone()
        dst = torch.full((16, 1, 128), -5, dtype=torch.bfloat16)
        reference = dst.clone().index_copy_(0, rows, src)
        assert try_copy_cpu_main(copy_plan, dst, src)
        assert torch.equal(dst.view(torch.uint8), reference.view(torch.uint8))
        assert torch.equal(src.view(torch.uint8), src_before.view(torch.uint8))


@pytest.mark.parametrize(("rows", "reason"), [
    ([2, 3, 3, 4], "overlap"),
    ([2, 3, 8, 1, 2], "overlap"),
    ([-1, 0], "bounds"),
    ([15, 16], "bounds"),
])
def test_invalid_row_runs_fail_closed(rows, reason):
    with pytest.raises(ValueError, match=reason):
        plan(rows)


def test_declines_expensive_or_incompatible_paths_without_mutating_targets():
    rows = torch.tensor([3, 4, 9, 10, 2])
    too_many = plan(rows.tolist(), limit=2)
    valid = plan(rows.tolist())
    src = torch.ones((5, 1, 128), dtype=torch.bfloat16)
    dst = torch.zeros((16, 1, 128), dtype=torch.bfloat16)
    strided = torch.zeros((16, 1, 256), dtype=torch.bfloat16)[..., ::2]
    assert too_many is None
    assert not try_copy_cpu_main(too_many, dst, src)
    assert not try_copy_cpu_main(valid, strided, src)
    assert not try_copy_cpu_main(valid, dst, src.to(torch.float32))
    assert not try_copy_cpu_main(valid, dst[:10], src)
    assert not try_copy_cpu_main(valid, dst, dst[:5])
    assert not bool(dst.any()) and not bool(strided.any())
    dst.index_copy_(0, rows, src)
    assert torch.equal(dst[rows], src)
