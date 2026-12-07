"""Restricted MiniMax MXFP8 projection adapter for a validated Marlin extension."""
from __future__ import annotations

import os
from hashlib import file_digest
from pathlib import Path


_GROUP = 32
# vLLM ScalarType fields: exponent=4, mantissa=3, signed, bias=0,
# finite_values_only, EXTD_RANGE_MAX_MIN=2 (scalar_type.py id encoding).
_E4M3FN_ID = 4 | (3 << 8) | (1 << 16) | (1 << 49) | (2 << 50)
# Frozen C reference: marlin_utils.py:460–487 (scale/bias permutations)
# and marlin_utils_fp8.py:394–400 (E8M0 lane order).
_GROUP_SCALE_PERM = tuple(i + 8 * j for i in range(8) for j in range(8))
_E8M0_LANE_PERM = (0, 2, 1, 3)
_BIAS_PERM = tuple(2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25))
_C_EXTENSION_SHA256 = "45e7c09451712a7a2dc3c732184c6cdc6588c0ee73dc776b52c181dad16429be"
_SCHEMAS = {
    "gptq_marlin_repack": (
        "_C::gptq_marlin_repack(Tensor b_q_weight, Tensor perm, SymInt size_k, "
        "SymInt size_n, int num_bits, bool is_a_8bit) -> Tensor"
    ),
    "marlin_gemm": (
        "_C::marlin_gemm(Tensor a, Tensor? c_or_none, Tensor b_q_weight, Tensor? b_bias_or_none, "
        "Tensor b_scales, Tensor? a_scales, Tensor? global_scale, Tensor? b_zeros_or_none, "
        "Tensor? g_idx_or_none, Tensor? perm_or_none, Tensor workspace, int b_type_id, "
        "SymInt size_m, SymInt size_n, SymInt size_k, bool is_k_full, bool use_atomic_add, "
        "bool use_fp32_reduce, bool is_zp_float) -> Tensor"
    ),
}


def _require_opt_in():
    if os.environ.get("HISPARSE_MINIMAX_SM80_MARLIN") != "1":
        raise RuntimeError("Marlin projection requires explicit experiment opt-in")


def load_c_ops(extension):
    """Load exactly the recorded C binary and reject preexisting operator bindings."""
    _require_opt_in()
    import torch

    path = Path(extension).resolve(strict=True)
    with path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != _C_EXTENSION_SHA256:
            raise ValueError("Marlin extension differs from the recorded C binary")
    if str(path) not in torch.ops.loaded_libraries:
        if any(hasattr(torch.ops._C, name) for name in _SCHEMAS):
            raise RuntimeError("Marlin _C ops already registered by another extension")
        torch.ops.load_library(str(path))
    for name, expected in _SCHEMAS.items():
        actual = torch._C._dispatch_find_schema_or_throw(f"_C::{name}", "").schema()
        if str(actual) != expected:
            raise RuntimeError(f"Marlin ABI schema mismatch for {name}")
    return dict(repack=torch.ops._C.gptq_marlin_repack, gemm=torch.ops._C.marlin_gemm,
                use_fp32_reduce=True)


def padded_shape(n, k):
    """Choose the cheaper of the archived Marlin thread tile families."""
    if n <= 0 or k <= 0 or k % _GROUP:
        raise ValueError("MXFP8 requires positive N and K divisible by 32")

    def align(value, block):
        return (value + block - 1) // block * block

    return min(
        ((align(n, 64), align(k, 128)), (align(n, 128), align(k, 64))),
        key=lambda shape: (shape[0] * shape[1], sum(shape)),
    )


def prepare_inputs(weight, scale):
    """Prepare GPTQ-layout int32 weights and Marlin-layout E8M0 scales."""
    import torch
    from torch.nn import functional as F

    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected E4M3 weight [N,K]")
    n, k = weight.shape
    padded_n, padded_k = padded_shape(n, k)
    if (scale.dtype != torch.uint8 or scale.shape != (n, k // _GROUP)
            or scale.device != weight.device):
        raise ValueError("Expected raw E8M0 scale [N,K/32] on the weight device")

    packed = weight.contiguous().view(torch.int32).T.contiguous()
    packed = F.pad(packed, (0, padded_n - n, 0, (padded_k - k) // 4))
    # PyTorch does not support every layout operation on E8M0. Permute bytes
    # directly, preserving checkpoint exponents, and reinterpret only at the end.
    # The padded FP8 weights are zero; E8M0 byte 0 is a finite positive scale.
    scale = F.pad(scale.T.contiguous(), (0, padded_n - n, 0, (padded_k - k) // _GROUP))
    scale = scale.reshape(-1, 64)[:, _GROUP_SCALE_PERM]
    scale = scale.reshape(-1, 4)[:, _E8M0_LANE_PERM].reshape(-1, padded_n)
    return packed, scale.contiguous().view(torch.float8_e8m0fnu), (padded_n, padded_k)


def _prepare_bias(bias, n, padded_n):
    from torch.nn import functional as F

    if bias.shape != (n,):
        raise ValueError("Expected bias matching the logical Marlin output width")
    return F.pad(bias, (0, padded_n - n)).reshape(-1, 32)[:, _BIAS_PERM].reshape(-1)


def projection_class(*, repack, gemm, use_fp32_reduce):
    """Return an SGL quant method for two caller-validated vLLM Marlin ops.

    The caller must pin the actual extension, ABI, and op schemas before
    passing the registered callables. This module never loads vLLM.
    """
    _require_opt_in()
    if not callable(repack) or not callable(gemm) or type(use_fp32_reduce) is not bool:
        raise ValueError("Expected validated Marlin ops and an explicit reduction mode")
    import torch
    from torch.nn import functional as F

    from runtime.compat.minimax_sm80 import Sm80Projection

    class Sm80MarlinProjection(Sm80Projection):
        # The inherited allocator retains the checkpoint's existing TP loader.
        # use_mxfp8 stays false so native fused QKV does not read packed weights.
        def process_weights_after_loading(self, layer):
            if hasattr(layer, "_marlin_projection_shape"):
                return
            weight = layer.weight.detach()
            scale = layer.weight_scale_inv.detach()
            if weight.device.type != "cuda" or torch.cuda.get_device_capability(weight.device) != (8, 0):
                raise ValueError("Marlin projection is restricted to SM80 CUDA weights")
            packed, scales, (padded_n, padded_k) = prepare_inputs(weight, scale)
            permutation = torch.empty(0, dtype=torch.int32, device=weight.device)
            repacked = repack(packed, permutation, padded_k, padded_n, 8, False)
            if (repacked.dtype != torch.int32 or repacked.device != weight.device
                    or repacked.shape != (padded_k // 16, padded_n * 4)):
                raise ValueError("Marlin repack returned an incompatible tensor")
            bias = getattr(layer, "bias", None)
            packed_bias = _prepare_bias(bias.detach(), weight.shape[0], padded_n) if bias is not None else None
            # C marlin_make_workspace_new (marlin_utils.py:408–433) uses
            # sms_count * max_blocks_per_sm, with max_blocks_per_sm defaulting to 1.
            sms = torch.cuda.get_device_properties(weight.device).multi_processor_count
            layer.register_buffer("_marlin_projection_workspace",
                                  torch.zeros(sms, dtype=torch.int32, device=weight.device),
                                  persistent=False)
            layer.register_buffer("_marlin_projection_bias", packed_bias, persistent=False)
            layer.weight = torch.nn.Parameter(repacked, requires_grad=False)
            layer.weight_scale_inv = torch.nn.Parameter(scales, requires_grad=False)
            layer._marlin_projection_shape = (*weight.shape, padded_n, padded_k)

        def apply(self, layer, x, bias=None):
            n, k, padded_n, padded_k = layer._marlin_projection_shape
            if x.dtype != torch.bfloat16 or x.shape[-1] != k or x.device != layer.weight.device:
                raise ValueError("Marlin projection requires local BF16 activations")
            activation = x.reshape(-1, k)
            if not activation.shape[0]:
                return x.new_empty(x.shape[:-1] + (n,))
            if k != padded_k:
                activation = F.pad(activation, (0, padded_k - k))
            activation = activation.contiguous()
            if bias is not None and bias is not layer.bias:
                raise ValueError("Marlin projection received a bias different from the loaded parameter")
            result = gemm(
                activation, None, layer.weight,
                layer._marlin_projection_bias if bias is not None else None, layer.weight_scale_inv,
                None, None, None, None, None, layer._marlin_projection_workspace,
                _E4M3FN_ID, activation.shape[0], padded_n, padded_k,
                True, False, use_fp32_reduce, False,
            )
            return result[:, :n].contiguous().reshape(x.shape[:-1] + (n,))

    return Sm80MarlinProjection
