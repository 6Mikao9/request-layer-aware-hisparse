"""Masked native C4 record write; supports graph capture and strided HMA pages."""

import triton
import triton.language as tl


@triton.jit
def _scatter(
    src,
    slots,
    dst,
    SRC_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
):
    i = tl.program_id(0)
    slot = tl.load(slots + i).to(tl.int64)
    if slot >= 0:
        col = tl.arange(0, 1024)
        data = tl.load(src + i * SRC_STRIDE + col, mask=col < 584, other=0)
        addr = (slot // PAGE) * DST_STRIDE + (slot % PAGE) * 584
        tl.store(dst + addr + col, data, mask=col < 584)


def scatter(src, slots, dst):
    if dst.stride(-1) != 1 or dst.stride(1) != 584 or not slots.is_contiguous():
        raise ValueError("invalid C4 destination stride")
    if slots.numel():
        _scatter[(slots.numel(),)](
            src, slots, dst, src.stride(0), dst.shape[1], dst.stride(0)
        )
