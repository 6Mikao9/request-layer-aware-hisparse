import ast
import os
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace

import pytest

from benchmarks.vllm_glm_indexer_sm80 import (
    DIGEST,
    ENCODER,
    FUSED_DIGEST,
    FUSED_PATH,
    PATH,
    fused_patched,
    patched,
)


def _run_triton_arithmetic_on_cpu(source):
    import torch

    # Run the patch's arithmetic with torch tensors. Signed int32 shifts are
    # equivalent here because the encoder masks out all but the sign bit.
    tl = SimpleNamespace(
        **{name: getattr(torch, name) for name in ("floor", "abs", "log2", "exp2", "int32", "float32", "uint8")},
        uint32=torch.int32,
        jit=lambda func: func,
        minimum=lambda values, threshold: values.clamp_max(threshold),
        maximum=lambda values, threshold: values.clamp_min(threshold),
        where=lambda condition, left, right: torch.where(condition, left, right),
    )
    namespace = {"triton": tl, "tl": tl}
    exec(source.replace(".to(tl.uint32, bitcast=True)", ".view(tl.int32)"), namespace)
    return namespace


def test_encode_fp8_e4m3fn_matches_torch_rounding_and_saturation():
    import torch

    encode = _run_triton_arithmetic_on_cpu(ENCODER)["_encode_fp8_e4m3fn_uint8"]
    representable = torch.arange(0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = (representable[:-1] + representable[1:]) * 0.5
    cases = torch.cat((
        representable,
        midpoints,
        torch.nextafter(midpoints, torch.zeros_like(midpoints)),
        torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
        torch.tensor([449., 464., 465., float("inf"), float("nan")]),
    ))
    cases = torch.cat((cases, -cases))
    # The fused writer uses saturating conversion. Torch's bare cast may
    # produce NaNs on overflow, so clamp only the reference input.
    expected = cases.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(encode(cases), expected)


def test_decode_fp8_e4m3fn_matches_torch_for_all_bytes():
    import torch

    source = os.getenv("R29_VLLM_SOURCE")
    if not source:
        pytest.skip("pass the pinned r29 vllm source directory")
    result = patched((Path(source) / PATH).read_bytes())
    decoder = next(
        node for node in ast.parse(result).body
        if isinstance(node, ast.FunctionDef) and node.name == "_decode_fp8_e4m3fn_uint8_sm80"
    )
    decode = _run_triton_arithmetic_on_cpu(ast.unparse(decoder))[decoder.name]
    cases = torch.arange(256).to(torch.uint8)
    expected = cases.view(torch.float8_e4m3fn).float()
    decoded = decode(cases)
    assert torch.equal(expected.isnan(), decoded.isnan())
    finite = expected.isfinite()
    assert torch.equal(expected[finite].view(torch.int32), decoded[finite].view(torch.int32))


def test_unknown_r29_indexer_rejected():
    with pytest.raises(ValueError, match="unrecognized"):
        patched(b"other build")
    with pytest.raises(ValueError, match="unrecognized"):
        fused_patched(b"other build")


def test_pinned_kernel_store_width_and_valid_context():
    source = os.getenv("R29_VLLM_SOURCE")
    if not source:
        pytest.skip("pass the pinned r29 vllm source directory")
    result = patched((Path(source) / PATH).read_bytes())
    assert sha256(result.encode()).hexdigest() == DIGEST
    writer = fused_patched((Path(source) / FUSED_PATH).read_bytes())
    assert sha256(writer.encode()).hexdigest() == FUSED_DIGEST
    funcs = {x.name:x for x in ast.parse(result).body if isinstance(x, ast.FunctionDef)}
    kernel = funcs["_paged_fp8_mqa_logits_sm80_kernel"]
    masks = {stmt.targets[0].id:compile(ast.Expression(stmt.value), "<mask>", "eval")
             for stmt in kernel.body if isinstance(stmt, ast.Assign)
             and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id in ("in_output", "valid")}
    store, = [n for n in ast.walk(kernel) if isinstance(n, ast.Call) and ast.unparse(n.func)=="tl.store"]
    assert ast.unparse(next(k.value for k in store.keywords if k.arg=="mask"))=="in_output"
    for width in (1, 31, 32, 33, 255, 257):
        for length in (0, 1, width-1, width, width+1):
            writes, reads = [], []
            for pos in range((width+31)//32*32):
                env = dict(positions=pos, output_width=width, context_len=length)
                env["in_output"] = eval(masks["in_output"],{},env)
                if env["in_output"]: writes.append(pos)
                if eval(masks["valid"],{},env): reads.append(pos)
            assert writes == list(range(width))
            assert reads == list(range(min(length,width)))

def test_native_packed_planes_partial_ssd_import_with_padded_blocks():
    import numpy as np
    import torch
    from benchmarks.vllm_glm_indexer_sm80 import index_planes
    from benchmarks.vllm_hma_ssd import GLMIndexRows
    span = 8
    raw = torch.arange(5 * 1200).to(torch.uint8).reshape(5,1200)
    cache = raw[:, :span * 132].view(5, span, 132)
    data, scales = index_planes(cache, 128)
    source = GLMIndexRows(cache, 132)
    places = [24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10]
    values = source[places]
    for row, pos in enumerate(places):
        b, s = divmod(pos, span)
        assert np.array_equal(values[row,:128], data[b,s].numpy())
        assert np.array_equal(values[row,128:], raw[b,1024+4*s:1028+4*s].numpy())
    dst = torch.full_like(raw, 211)
    sink = GLMIndexRows(dst[:, :span*132].view_as(cache),132)
    sink[list(range(8,16))+[32,33,34]] = values
    for i in range(3):
        assert torch.equal(dst[4,128*i:128*i+128],raw[1,128*i:128*i+128])
        assert torch.equal(dst[4,1024+4*i:1028+4*i], raw[1,1024+4*i:1028+4*i])
    assert (dst[:,1056:] == 211).all()
    assert (dst[4,1036:1056] == 211).all()
