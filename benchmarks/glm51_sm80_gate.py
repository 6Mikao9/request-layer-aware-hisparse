"""GLM SM80 operator qualification with the SGLang ABI and independently decoded packed cache."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from runtime.compat.glm51_sm80 import adapters, kernel_modules


def reference_prefill(q, kv, w, start, end, clean_logits=False):
    k, s = kv
    scores = torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
    out = (scores * w[:, :, None]).sum(1) * s.reshape(1, -1)
    ids = torch.arange(len(k), device=q.device)
    return out.masked_fill(
        (ids < start[:, None]) | (ids >= end[:, None]), float("-inf")
    )


def reference_paged(q, kv, w, lens, table, max_model_len, clean_logits=False):
    pages, size, _, _ = kv.shape
    flat = kv.reshape(pages, -1)
    k = (
        flat[:, : size * 128]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .reshape(pages, size, 128)
        .float()
    )
    scales = flat[:, size * 128 :].contiguous().view(torch.float32).reshape(pages, size)
    seq = torch.arange(max_model_len, device=q.device)
    ids = table[:, seq // size].long()
    keys = k[ids, seq % size]
    dots = torch.einsum("bhd,bnd->bhn", q[:, 0].float(), keys).relu()
    result = (dots * w[:, :, None]).sum(1) * scales[ids, seq % size]
    return result.masked_fill(seq >= lens[:, None], float("-inf"))


def reference_mla(q, kv, idx, sm_scale):
    ids = idx[:, 0, :].long()
    valid = (ids >= 0) & (ids < len(kv))
    selected = kv[:, 0][ids.clamp(0, len(kv) - 1)].float()
    logits = torch.einsum("thd,tkd->thk", q.float(), selected) * sm_scale
    p = logits.masked_fill(~valid[:, None, :], float("-inf")).softmax(-1).nan_to_num()
    return torch.einsum("thk,tkd->thd", p, selected[:, :, :512]).to(torch.bfloat16)


def gate(device, kernels=None):
    if device == "cuda" and torch.cuda.get_device_capability() != (8, 0):
        raise ValueError("expected an SM80 GPU")
    torch.manual_seed(37)
    if device == "cuda":
        mqa, mla = kernel_modules(kernels)
    else:
        mqa = NS(
            fp8_mqa_logits_triton=reference_prefill,
            fp8_paged_mqa_logits_triton=reference_paged,
        )
        mla = NS(triton_mla_sparse_attention=reference_mla)
    pre, decode, attention = adapters(mqa, mla, torch, lambda d: None)

    def rand(shape):
        return torch.randn(shape, device=device)

    def ints(data):
        return torch.tensor(data, device=device, dtype=torch.int32)

    b, h, d, page = 2, 32, 128, 64
    q = rand((b, h, d)).to(torch.float8_e4m3fn)
    k = rand((3 * page, d)).to(torch.float8_e4m3fn)
    scales = rand((3 * page,)).abs() + 0.125
    weights = rand((b, h))
    start, end = ints([3, 19]), ints([47, 98])
    actual = pre(q, (k, scales), weights, start, end, clean_logits=True)
    expected = reference_prefill(q, (k, scales), weights, start, end)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=0.3)
    raw = torch.cat(
        [
            k.view(torch.uint8).reshape(3, page * d),
            scales.view(torch.uint8).reshape(3, page * 4),
        ],
        1,
    ).view(3, page, 1, 132)
    table = ints([[2, 0], [1, 2]])
    lens = ints([79, 92])
    ids = ints(
        [
            [4, -1, 13, 8, 9, 7, 6, 5, 1, -1, 4, 3, 6],
            [31, 20, 18, -1, 2, 1, 0, 6, 4, 8, 9, 1, 11],
        ]
    )
    valid_width = ints([8, 10])
    aq = rand((b, 8, 576)).bfloat16()
    av = rand((64, 1, 576)).bfloat16()

    def actual_forward():
        return (
            decode(
                q[:, None],
                raw,
                weights,
                lens[:, None],
                table,
                None,
                100,
                clean_logits=True,
            ),
            attention(None, aq, av, 512, ids, 0.03125, valid_width, None),
        )

    def check(observed):
        ex = reference_paged(q[:, None], raw, weights, lens, table, 100)
        mask = torch.arange(ids.shape[1], device=device)[None, :] < valid_width[:, None]
        ey = reference_mla(aq, av, torch.where(mask, ids, -1)[:, None, :], 0.03125)
        torch.testing.assert_close(observed[0], ex, rtol=0.015, atol=0.3)
        torch.testing.assert_close(
            observed[1].float(), ey.float(), rtol=0.035, atol=0.035
        )

    check(actual_forward())
    if device == "cuda":
        from runtime.compat.glm51_sm80_quant import act_quant

        x = rand((128, 128)).bfloat16()
        x[0].zero_()
        for fmt in (None, "ue8m0"):
            fp, sc = act_quant(x, 128, fmt)
            ref_scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-4) * (
                1 / 448
            )
            if fmt:
                ref_scale = torch.exp2(ref_scale.log2().ceil())
            torch.testing.assert_close(sc, ref_scale)
            torch.testing.assert_close(
                fp.view(torch.uint8),
                (x.float() / ref_scale)
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
                .view(torch.uint8),
                rtol=0,
                atol=0,
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = actual_forward()
        table.copy_(ints([[1, 0], [2, 1]]))
        ids.copy_(ids.flip(-1))
        g.replay()
        check(out)
    return {
        "device": device,
        "real_triton": device == "cuda",
        "cuda_graph_replayed": device == "cuda",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--kernels", type=Path)
    a = p.parse_args()
    if a.device == "cuda" and not a.kernels:
        p.error("CUDA gate requires --kernels PREPARED")
    print(json.dumps(gate(a.device, a.kernels)))
