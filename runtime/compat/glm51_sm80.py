"""Port the pinned GLM Hybrid SM80 MQA and sparse-MLA kernels to native SGLang row ABI."""

import hashlib
import importlib
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

KERNELS = (
    Path(__file__).resolve().parents[2]
    / "reference/glm-hybrid-sm80/third-party/patches/vllm-pr-38476/files/vllm/v1/attention/ops"
)
PINS = {
    "mqa_logits_triton": "0ad55e7f5be5341fead7605e3f6d62f83d4008c881af4c7d0dcac8bb16aa9e21",
    "triton_mla_sparse_kernel": "c1a0186f43fd08ffcc397ad1731a8757979de4dc54d0b91ee99fe0afcc91a518",
}
SGL = {
    "srt/layers/attention/dsa/utils.py": "277294e08c5df8b9a092dfc3c1992fe2a6d630da03b10248fee1af8727a9f558",
    "srt/layers/attention/dsa/dsa_indexer.py": "67afa100354e23cd3c5bcbae32d14ac0e93d9c4deaa3cf957e090613a3e8f209",
    "srt/layers/attention/dsa_backend.py": "64ef7fd277e13af9203efafd45d51ba242e150d519e56525cbf0fdc8dd674092",
    "kernels/ops/quantization/act_quant_triton.py": "b41967420e3242d0cfb3970375ccdfdc829cfd36656499c0b72bf8c20e38ca39",
    "kernels/ops/attention/dsa/triton_sparse_mla.py": "8d606e75303a64cbfdf5f2e3c48056f1048bfa39f23a2b3b214ce2d489da3282",
    "kernels/ops/attention/dsa/triton_sparse_mla_decode.py": "8ced5f236b0ada9441b1c061e73feb267f3543e064e397c3aa67e2c51efd583a",
}


# Each entry is set after the corresponding real dispatch returned during CUDA graph capture.
CAPTURED = {"paged_index": False, "sparse_mla": False}


def captured_dispatch(name, fn, torch):
    def invoke(*args, **kwargs):
        result = fn(*args, **kwargs)
        if not CAPTURED[name] and torch.cuda.is_current_stream_capturing():
            CAPTURED[name] = True
        return result

    return invoke


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(package):
    for path, expected in SGL.items():
        if digest((package / path).read_bytes()) != expected:
            raise ValueError("incompatible SGLang GLM SM80 source " + path)


def sources():
    data = {}
    for name, sha in PINS.items():
        raw = (KERNELS / (name + ".py")).read_bytes()
        if digest(raw) != sha:
            raise ValueError("vendored GLM SM80 kernel digest mismatch")
        code = raw.decode().replace("\r\n", "\n")
        if name == "mqa_logits_triton":
            code = code.replace(
                "from vllm.triton_utils import tl, triton",
                "import triton\nimport triton.language as tl",
            )
            # The physical last page can exceed the output width. Mask the write
            # even when clean_logits is false; the next row starts at that width.
            edits = {
                "    stride_l_n,\n    next_n: tl.constexpr,": (
                    "    stride_l_n,\n    output_width,\n    next_n: tl.constexpr,"
                ),
                "        logits_ptr + token_id * stride_l_t + k_offset * stride_l_n,\n        out,\n        mask=mask_n,": (
                    "        logits_ptr + token_id * stride_l_t + k_offset * stride_l_n,\n"
                    "        out,\n        mask=mask_n & (k_offset < output_width),"
                ),
                "        logits.stride(1),\n        next_n=next_n,": (
                    "        logits.stride(1),\n        max_model_len,\n        next_n=next_n,"
                ),
            }
            for original, replacement in edits.items():
                if code.count(original) != 1:
                    raise ValueError("unexpected paged GLM index output layout")
                code = code.replace(original, replacement)
        else:
            code = code.replace(
                "from vllm.triton_utils import LOG2E, LOGE2, tl, triton",
                "import math\nimport triton\nimport triton.language as tl\nLOG2E = math.log2(math.e)\nLOGE2 = math.log(2.0)",
            )
            code = code.replace(
                "from vllm.utils.platform_utils import num_compute_units",
                "def num_compute_units(index):\n    return torch.cuda.get_device_properties(index).multi_processor_count",
            )
        if "from vllm" in code:
            raise ValueError("unadapted vLLM import")
        compile(code, name, "exec")
        data[name] = code.encode()
    return data


def prepare(dest):
    kernels = sources()
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in kernels.items():
        (dest / (name + ".py")).write_bytes(data)
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "original": PINS,
                "ported": {k: digest(v) for k, v in kernels.items()},
                "source": "Apache-2.0 vLLM PR 38476; framework imports only",
            }
        )
    )


def kernel_modules(root):
    expected = sources()
    modules = []
    for name, data in expected.items():
        path = root / (name + ".py")
        if path.read_bytes() != data:
            raise ValueError("modified runtime kernel " + name)
        spec = importlib.util.spec_from_file_location("glm51_sgl_sm80_" + name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        modules.append(mod)
    return modules


def adapters(mqa, mla, torch, check_device):
    def prefill(q, kv, weights, ks, ke, clean_logits=False):
        k, scale = kv
        if (
            q.ndim != 3
            or q.dtype != torch.float8_e4m3fn
            or q.shape[-1] != 128
            or k.dtype != q.dtype
            or k.ndim != 2
            or k.shape[-1] != 128
            or scale.dtype != torch.float32
            or weights.dtype != torch.float32
            or weights.shape != q.shape[:2]
            or scale.numel() != len(k)
        ):
            raise ValueError("unexpected native GLM prefill index ABI")
        check_device(q.device)
        return mqa.fp8_mqa_logits_triton(
            q, (k, scale), weights, ks, ke, clean_logits=clean_logits
        )

    def decode(
        q,
        kv,
        weights,
        context_lens,
        block_table,
        schedule_metadata,
        max_seq_len,
        clean_logits=False,
        indices=None,
    ):
        if (
            indices is not None
            or q.ndim != 4
            or q.shape[1] != 1
            or q.shape[-1] != 128
            or q.dtype != torch.float8_e4m3fn
            or kv.dtype != torch.uint8
            or kv.shape[2:] != (1, 132)
            or weights.dtype != torch.float32
            or weights.shape != (q.shape[0], q.shape[2])
            or context_lens.shape not in ((len(q),), (len(q), 1))
        ):
            raise ValueError("unexpected native GLM paged index ABI")
        check_device(q.device)
        return mqa.fp8_paged_mqa_logits_triton(
            q,
            kv,
            weights,
            context_lens.reshape(-1).contiguous(),
            block_table,
            max_model_len=max_seq_len,
            clean_logits=clean_logits,
        )

    @lru_cache(maxsize=32)
    def columns(device, width):
        return torch.arange(width, device=device)

    def attention(
        self,
        q_all,
        kv_cache,
        v_head_dim,
        page_table_1,
        sm_scale,
        topk_length=None,
        attn_sink=None,
    ):
        if (
            q_all.ndim != 3
            or q_all.dtype != torch.bfloat16
            or q_all.shape[-1] != 576
            or kv_cache.dtype != q_all.dtype
            or kv_cache.shape[1:] != (1, 576)
            or page_table_1.ndim != 2
            or len(page_table_1) != len(q_all)
            or page_table_1.dtype not in (torch.int32, torch.int64)
            or v_head_dim != 512
            or attn_sink is not None
        ):
            raise ValueError("unexpected native GLM sparse MLA ABI")
        check_device(q_all.device)
        ids = page_table_1
        if topk_length is not None and topk_length.shape[0] == len(q_all):
            if topk_length.ndim != 1:
                raise ValueError("invalid FlashMLA topk_length")
            ids = torch.where(
                columns(ids.device, ids.shape[1]) < topk_length[:, None], ids, -1
            )
        if ids.shape[-1] % 16:
            ids = torch.nn.functional.pad(ids, (0, (-ids.shape[-1]) % 16), value=-1)
        return mla.triton_mla_sparse_attention(
            q_all, kv_cache, ids.to(torch.int32).contiguous().unsqueeze(1), sm_scale
        )

    return prefill, decode, attention


@lru_cache(maxsize=1)
def install():
    import torch
    import sglang

    verify(Path(sglang.__file__).resolve().parent)
    mqa, mla = kernel_modules(Path(os.environ["GLM51_SM80_KERNELS"]))

    @lru_cache(maxsize=None)
    def check_device(device):
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("GLM SM80 kernels require compute capability 8.0")

    prefill, decode, attn = adapters(mqa, mla, torch, check_device)
    # Pinned SGLang chooses its native SM count and schedule builder under this flag.
    # The Triton indexers consume the real page table and lengths directly.
    if (
        os.environ.get("SGLANG_FP8_PAGED_MQA_LOGITS_TORCH") != "1"
        or os.environ.get("SGLANG_DISABLE_DSA_INDEXER_FUSION") != "1"
    ):
        raise ValueError("SM80 worker launch environment differs")
    from sglang.srt.layers.attention.dsa import utils

    utils._fp8_mqa_logits_torch = prefill
    utils._fp8_paged_mqa_logits_torch = captured_dispatch("paged_index", decode, torch)
    utils.resolve_fp8_mqa_logits_fn.cache_clear()
    utils.resolve_fp8_paged_mqa_logits_fn.cache_clear()
    from sglang.srt.layers.attention.dsa import dsa_indexer

    dsa_indexer.can_use_dsa_fused_store = lambda *args: False
    from runtime.compat.glm51_sm80_quant import act_quant

    importlib.import_module(
        "sglang.kernels.ops.quantization.act_quant_triton"
    ).act_quant = act_quant
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    DeepseekSparseAttnBackend._forward_flashmla_sparse = captured_dispatch(
        "sparse_mla", attn, torch
    )
