"""Opt-in ordered-run copies for CPU main KV, disabled by default."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CpuCopyPlan:
    rows: int
    target_end: int
    runs: tuple[tuple[int, int, int], ...]


def plan_cpu_main_copy(rows, *, target_rows, max_runs):
    """Plan once per request from its exact row vector, in source-token order.

    A None result must use the original scatter route with its own validation.
    A plan is valid only for this allocation and must not survive slot reuse.
    """
    if type(max_runs) is not int or max_runs <= 0 or type(target_rows) is not int or target_rows <= 0:
        raise ValueError("expected positive target capacity and run limit")
    if rows.device.type != "cpu":
        return None
    if rows.ndim != 1 or not rows.numel() or rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected a nonempty one-dimensional integer row vector")
    low, high = torch.aminmax(rows)
    if int(low) < 0 or int(high) >= target_rows:
        raise ValueError("CPU main KV rows exceed target bounds")
    count = rows.numel()
    cuts = torch.nonzero(rows[1:] != rows[:-1] + 1, as_tuple=True)[0]
    if cuts.numel() + 1 > max_runs:
        return None
    starts = [0, *(i + 1 for i in cuts.tolist())]
    runs = tuple((start, int(rows[start]), stop - start)
                 for start, stop in zip(starts, starts[1:] + [count], strict=True))
    intervals = sorted((target, target + length) for _, target, length in runs)
    if any(end > next_start for (_, end), (next_start, _) in zip(intervals, intervals[1:])):
        raise ValueError("CPU main KV runs overlap destination rows")
    return CpuCopyPlan(count, intervals[-1][1], runs)


def try_copy_cpu_main(plan, dst, src):
    """Apply a valid plan to one dense BF16 K/V tensor; otherwise leave it alone."""
    if (plan is None or src.device.type != "cpu" or dst.device.type != "cpu"
            or src.dtype != torch.bfloat16 or dst.dtype != torch.bfloat16
            or src.shape != (plan.rows, 1, 128) or dst.shape[1:] != (1, 128)
            or dst.shape[0] < plan.target_end or not src.is_contiguous() or not dst.is_contiguous()):
        return False
    src_address, dst_address = src.data_ptr(), dst.data_ptr()
    src_end = src_address + src.numel() * src.element_size()
    dst_end = dst_address + dst.numel() * dst.element_size()
    if src_address < dst_end and dst_address < src_end:
        return False
    for source, target, count in plan.runs:
        dst.narrow(0, target, count).copy_(src.narrow(0, source, count))
    return True
