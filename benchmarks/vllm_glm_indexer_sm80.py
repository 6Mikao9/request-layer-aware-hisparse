"""Bound the r29 GLM SM80 paged-logit write to its true output width."""
import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import sys
from textwrap import indent

from benchmarks.vllm_dsv4_abi import materialize
from benchmarks.vllm_hma_geometry import GLM_PINS

MODULE = "vllm.model_executor.layers.sparse_attn_indexer"
PATH = "model_executor/layers/sparse_attn_indexer.py"
DIGEST = "ae02266f72d58350dbe97de04a673c24f726cdf163b2ded60fcd2f420b591da2"


FUSED = "vllm.models.deepseek_v32.common.kernels"
FUSED_PATH = "models/deepseek_v32/common/kernels.py"
FUSED_DIGEST = "957e8fa92bdff07aacc247a39e09c15b3ba238f6a9706bbe14c43411e3ec0c85"
FUSED_ORIGINAL = "329977d761cad6418d8addd6cd02dc290023b36db32bd3c739e71d1f6ec8a7ce"


# Pinned r29 DeepSeek-V4 E4M3FN encoder (Apache-2.0), plus signed zero/NaN and saturation.
ENCODER = '''@triton.jit
def _round_fp8_e4m3fn_nearest_even(values):
    floor = tl.floor(values)
    fraction = values - floor
    rounded_up = (fraction > 0.5) | (
        (fraction == 0.5) & ((floor.to(tl.int32) & 1) == 1)
    )
    return floor + rounded_up.to(tl.float32)


@triton.jit
def _encode_fp8_e4m3fn_uint8(values):
    """Encode OCP E4M3FN bits without an architecture-specific FP8 type."""
    abs_values = tl.minimum(tl.abs(values), 448.0)
    safe_values = tl.maximum(abs_values, 0.015625)
    exponent = tl.floor(tl.log2(safe_values))
    normal_fraction = (safe_values / tl.exp2(exponent) - 1.0) * 8.0
    normal_mantissa = _round_fp8_e4m3fn_nearest_even(normal_fraction)
    carry = normal_mantissa >= 8.0
    exponent = exponent + carry.to(tl.float32)
    normal_mantissa = tl.where(carry, 0.0, normal_mantissa)
    exponent_code = (exponent + 7.0).to(tl.int32)
    subnormal_code = _round_fp8_e4m3fn_nearest_even(abs_values * 512.0)
    is_subnormal = abs_values < 0.015625
    magnitude_code = tl.where(
        is_subnormal,
        subnormal_code.to(tl.int32),
        exponent_code * 8 + normal_mantissa.to(tl.int32),
    )
    magnitude_code = tl.where(values != values, 0x7F, magnitude_code)
    sign_bit = (values.to(tl.uint32, bitcast=True) >> 24) & 0x80
    return (magnitude_code | sign_bit).to(tl.uint8)'''


def sub(src, old, new):
    if src.count(old) != 1:
        raise ValueError('unexpected GLM SM80 source: ' + old[:70])
    return src.replace(old, new)


def fused_patched(raw):
    if hashlib.sha256(raw).hexdigest() != FUSED_ORIGINAL:
        raise ValueError("unrecognized GLM fused index writer")
    src = raw.decode()
    for slot in ("slot_mapping_ptr", "indexer_slot_mapping_ptr"):
        before = f"            slot_idx = tl.load({slot} + tok_idx)\n"
        if src.count(before) != 1:
            raise ValueError("unexpected fused cache writer")
        src = src.replace(before, before + "            if slot_idx < 0:\n                return\n")
    src = sub(src, "@triton.jit\ndef _fp8_ue8m0_quantize(vals):", ENCODER + "\n\n@triton.jit\ndef _fp8_ue8m0_quantize(vals, AS_BYTES: tl.constexpr):")
    src = sub(src, '    fp8_vals = tl.div_rn(vals, scale).to(tl.float8e4nv)', '    scaled = tl.div_rn(vals, scale)\n    if AS_BYTES:\n        fp8_vals = _encode_fp8_e4m3fn_uint8(scaled)\n    else:\n        fp8_vals = scaled.to(tl.float8e4nv)')
    src = sub(src, '_fp8_ue8m0_quantize(vals)', '_fp8_ue8m0_quantize(vals, kv_cache_ptr.dtype.element_ty == tl.uint8)')
    src = sub(src, '_fp8_ue8m0_quantize(index_q)', '_fp8_ue8m0_quantize(index_q, index_q_fp8_ptr.dtype.element_ty == tl.uint8)')
    src = sub(src, 'if indexer_k_cache.dtype == torch.uint8:', 'if current_platform.is_cuda() and current_platform.is_device_capability(80):\n            indexer_k_cache = indexer_k_cache.view(torch.uint8)\n        elif indexer_k_cache.dtype == torch.uint8:')
    src = sub(src, '        index_q_fp8,\n        index_q_fp8.stride(0),', '        index_q_fp8.view(torch.uint8) if current_platform.is_cuda() and current_platform.is_device_capability(80) else index_q_fp8,\n        index_q_fp8.stride(0),')
    # A constexpr early return inside a runtime branch does not prevent Triton
    # from lowering its later FP8 casts on SM80. Specialize the entire pack.
    start = src.index("    if pid == 2:\n        # ql_nope quantize")
    end = src.index("    elif pid == 0:", start)
    pack = sub(src[start:end], "        if not QUANTIZE_MQA:\n            return\n", "")
    remaining = src[end:].replace("    elif pid == 0:", "    if pid == 0:", 1)
    src = src[:start] + "    if QUANTIZE_MQA:\n" + indent(pack, "    ") + remaining
    compile(src, FUSED_PATH, "exec")
    return src


def index_planes(cache, head_dim):
    import torch
    if cache.ndim != 3 or cache.dtype != torch.uint8 or head_dim != 128 or cache.shape[-1] != 132:
        raise ValueError("expected native r29 GLM index storage (pages, tokens, 132)")
    pages, span, width = cache.shape
    raw = cache.view(pages, span * width)
    data = raw[:, :span * head_dim].view(pages, span, head_dim)
    scales = raw[:, span * head_dim:].view(torch.float32).view(pages, span)
    return data, scales


def patched(raw):
    if hashlib.sha256(raw).hexdigest() != GLM_PINS[PATH]:
        raise ValueError("unrecognized r29 GLM indexer")
    source = raw.decode()
    for before, after in (
        ("    stride_logits_pos: tl.int64,\n    NEXT_N:", "    stride_logits_pos: tl.int64,\n    output_width: tl.int64,\n    NEXT_N:"),
        ("    valid = positions < context_len", "    in_output = positions < output_width\n    valid = in_output & (positions < context_len)"),
        ("        + positions * stride_logits_pos,\n        logits,\n", "        + positions * stride_logits_pos,\n        logits,\n        mask=in_output,\n"),
        ("        logits.stride(1),\n        NEXT_N=next_n,", "        logits.stride(1),\n        max_model_len,\n        NEXT_N=next_n,"),
    ):
        if source.count(before) != 1:
            raise ValueError("ambiguous SM80 paged kernel edit")
        source = source.replace(before, after)
    source = sub(source, 'return tl.where(exponent == 0, subnormal, normal) * sign', "value = tl.where(exponent == 0, subnormal, normal) * sign\n    return tl.where((bits & 0x7F) == 0x7F, float('nan'), value)")
    source = sub(source, '                    q_quant[:num_decode_tokens], decode_lens\n', '                    q_quant[:num_decode_tokens].view(torch.uint8) if current_platform.is_cuda() and current_platform.is_device_capability(80) else q_quant[:num_decode_tokens], decode_lens, pad_value=0\n')
    start = source.index("    # Slice the scale suffix")
    end = source.index("    logits = torch.empty(", start)
    source = (source[:start] + "    from benchmarks.vllm_glm_indexer_sm80 import index_planes\n"
              + "    kv_cache, kv_scales = index_planes(kv_cache, head_dim)\n\n" + source[end:])
    compile(source, PATH, "exec")
    return source


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (MODULE, FUSED):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        source = (patched if fullname == MODULE else fused_patched)(Path(spec.origin).read_bytes())
        local = materialize(fullname, source)
        spec.origin = str(local)
        spec.loader = importlib.machinery.SourceFileLoader(fullname, str(local))
        return spec


def evidence():
    import inspect
    result = {"index_planes": hashlib.sha256(inspect.getsource(index_planes).encode()).hexdigest()}
    for name, expected in ((MODULE, DIGEST), (FUSED, FUSED_DIGEST)):
        source = Path(sys.modules[name].__file__)
        if source.parent.name != expected or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("GLM worker loaded different " + name)
        result[name] = expected
    return json.dumps(result, sort_keys=True)



def gate():
    import torch
    from vllm.model_executor.layers import sparse_attn_indexer as mod
    if torch.cuda.get_device_capability() != (8, 0):
        raise ValueError("gate requires SM80")
    width, block, heads, dim = 35, 16, 16, 128
    q = torch.ones(2, 1, heads, dim, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    kv = torch.ones(6, block, dim, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.ones(6, block, device="cuda")
    weights = torch.ones(2, heads, device="cuda")
    contexts = torch.tensor([[19], [35]], device="cuda", dtype=torch.int32)
    pages = torch.tensor([[1, 2, 4], [3, 5, 0]], device="cuda", dtype=torch.int32)
    out = torch.full((2, 64), 17., device="cuda")
    def run():
        mod._paged_fp8_mqa_logits_sm80_kernel[(2, 2)](
            q, kv, scales, weights, contexts, pages, out, *q.stride(), *kv.stride(),
            *scales.stride(), *weights.stride(), *contexts.stride(), *pages.stride(),
            *out.stride(), width, NEXT_N=1, NUM_HEADS=heads, HEAD_DIM=dim,
            BLOCK_SIZE=block, BLOCK_N=32, num_warps=8, num_stages=2)
    from vllm.models.deepseek_v32.common import kernels
    from vllm import _custom_ops as ops
    cache = torch.zeros(6, block, 132, device="cuda", dtype=torch.uint8)
    slots = torch.arange(6*block, device="cuda", dtype=torch.int64)
    amplitudes = (2.0 ** ((slots % 5) - 2)).to(torch.bfloat16)
    keys = amplitudes[:, None].expand(-1, dim).contiguous()
    ops.indexer_k_quant_and_cache(keys, cache, slots, 128, "ue8m0")
    # CP1 normally inserts K from fused_norm_rope. A preceding sentinel page
    # catches a negative padding slot in the captured batch.
    guarded = torch.full((8, block, 132), 17, device="cuda", dtype=torch.uint8)
    normal = guarded[1:7]
    normal.zero_()
    ones = lambda *shape: torch.ones(shape, device="cuda", dtype=torch.bfloat16)
    positions = torch.zeros(2, dtype=torch.int64, device="cuda")
    mapping = torch.tensor([17, -1], dtype=torch.int64, device="cuda")
    rope = torch.cat((ones(1, 32), torch.zeros_like(ones(1, 32))), dim=1)
    index_bias = ones(dim)
    fused_args = (positions, ones(2,128), ones(128), 1e-5, ones(2,512), ones(512), 1e-5,
                  ones(2,64), rope, ones(2,dim), ones(dim), index_bias, 1e-5, rope,
                  torch.zeros(2, 32, dtype=torch.int32, device="cuda"))
    def fused():
        kernels.fused_norm_rope(*fused_args, slot_mapping=mapping, indexer_k_cache=normal)
    fused()
    expected = torch.zeros_like(normal)
    ops.indexer_k_quant_and_cache(ones(1,dim), expected, mapping[:1], 128, "ue8m0")
    assert torch.equal(normal, expected) and (guarded[[0,7]] == 17).all().item()

    # Index Q still quantizes when the main MQA query uses the BF16 backend.
    # Each row contains exact FP8 values and ties, at two distinct scales.
    q_pattern = torch.tensor(
        [448, -448, 1.0625, 1.1875, -1.0625, -1.1875,
         0.0009765625, -0.0009765625, 0.0029296875, 0.0146484375],
        dtype=torch.float32,
    ).repeat(13)[:dim]
    q_scales = torch.tensor([0.5, 2.0])[:, None, None]
    index_q_cpu = (q_pattern * q_scales).expand(2, heads, dim).to(torch.bfloat16)
    index_q = index_q_cpu.contiguous().cuda()
    expected_q = (index_q_cpu.float() / q_scales).to(torch.float8_e4m3fn).view(torch.uint8).cuda()
    q_pe, q_nope = ones(2, heads, 64), ones(2, heads, 512)
    q_scale = torch.ones(1, device="cuda")
    index_weights = torch.arange(1, 2 * heads + 1, device="cuda", dtype=torch.float32).view(2, heads)
    expected_weights = index_weights * q_scales[:, :, 0].cuda() * 0.25 * 0.5

    def fused_q():
        return kernels.fused_q(
            positions, q_pe, rope, index_q, rope, q_nope, q_scale,
            index_weights, 0.25, 0.5, quantize_mqa=False,
        )

    def compare_q(result):
        quantized, scaled_weights, mqa = result
        assert quantized.dtype == torch.float8_e4m3fn
        torch.testing.assert_close(quantized.view(torch.uint8), expected_q, rtol=0, atol=0)
        torch.testing.assert_close(scaled_weights, expected_weights, rtol=0, atol=0)
        torch.testing.assert_close(mqa, q_pe, rtol=0, atol=0)

    compare_q(fused_q())

    def native():
        return mod._paged_fp8_mqa_logits_sm80(q, cache, weights, contexts, pages, width, dim)
    def compare(output):
        for i in range(2):
            n = int(contexts[i, 0].item())
            cols = torch.arange(n, device="cuda")
            indices = pages[i, cols // block].long() * block + cols % block
            torch.testing.assert_close(output[i, :n], amplitudes[indices].float() * heads * dim)
            assert output[i, n:].isneginf().all().item()
    run()
    compare(native())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
        result = native()
        fused()
        q_result = fused_q()
    for length in (19, 33, 1):
        contexts[0, 0] = length
        graph.replay()
        compare(result)
        compare_q(q_result)
        assert torch.equal(normal, expected) and (guarded[[0,7]] == 17).all().item()
        for i, n in enumerate((length, width)):
            assert (out[i, :n] == heads * dim).all().item()
            assert out[i, n:width].isneginf().all().item()
            assert (out[i, width:] == 17).all().item()
    return dict(source_sha256=evidence(), graph_replays=3, fused_index_q=True,
                output_width=width, guard_floats_per_row=29)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--gpu-gate", action="store_true")
    args = p.parse_args()
    src = patched((args.source / PATH).read_bytes())
    writer = fused_patched((args.source / FUSED_PATH).read_bytes())
    print(json.dumps(dict(reader=hashlib.sha256(src.encode()).hexdigest(), writer=hashlib.sha256(writer.encode()).hexdigest())))
    if args.gpu_gate:
        sys.meta_path.insert(0, Finder())
        print(json.dumps(gate()))
