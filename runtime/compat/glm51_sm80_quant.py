"""GLM index E4M3FN group quantization using integer byte stores on SM80."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _quant(X, Y, S, ROUND: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, D)
    x = tl.load(X + row * D + i).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4) * (1.0 / 448.0)
    if ROUND:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))
    z = tl.minimum(tl.abs(x / scale), 448.0)
    exponent = tl.maximum(((z.to(tl.int32, bitcast=True) >> 23) & 255) - 127, -6)
    units = libdevice.rint(z * tl.exp2((3 - exponent).to(tl.float32))).to(tl.int32)
    normal = (exponent + 7) * 8 + units - 8
    bits = tl.where(z < 0.015625, units, normal)
    sign = (x.to(tl.int32, bitcast=True) >> 24) & 128
    tl.store(Y + row * D + i, (sign | bits).to(tl.uint8))
    tl.store(S + row, scale)


def act_quant(x, block_size=128, scale_fmt=None):
    if (
        block_size != 128
        or x.shape[-1] != 128
        or x.dtype not in (torch.bfloat16, torch.float32)
    ):
        raise ValueError(
            "SM80 GLM indexer expects finite 128-wide BF16/FP32 index vectors"
        )
    x = x.contiguous()
    raw = torch.empty_like(x, dtype=torch.uint8)
    scales = torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)
    if scales.numel():
        _quant[(scales.numel(),)](x, raw, scales, scale_fmt is not None, 128)
    return raw.view(torch.float8_e4m3fn), scales
