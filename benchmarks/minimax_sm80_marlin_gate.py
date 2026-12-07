"""Single-SM80 Marlin projection gate with synthetic weights at measured TP4 shapes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


# Measured in results/pr14-a100-20261129/minimax-tp4-framework-memory-audit.json.
_CASES = (
    ("synthetic_padding_and_bias", 65, 96, True),
    ("tp4_attention_qkv", 2304, 6144, False),
    ("tp4_attention_output", 6144, 2048, False),
    ("tp4_shared_expert_gate_up", 1536, 6144, False),
    ("tp4_shared_expert_down", 6144, 768, False),
    ("tp4_dense_gate_up", 6144, 6144, False),
)
_BATCHES = (1, 8, 16)


def _case(torch, method_class, dequantize, case, seed):
    name, n, k, with_bias = case
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(seed)

    def random_normal(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device, generator=generator)

    config = SimpleNamespace(is_checkpoint_fp8_serialized=True, use_mxfp8=True, weight_block_size=[1, 32])
    method = method_class(config)
    layer = torch.nn.Module()
    weight = (random_normal(n, k) / 4).to(torch.float8_e4m3fn)
    scale = torch.randint(121, 128, (n, k // 32), dtype=torch.uint8, device=device, generator=generator)
    bias = random_normal(n) / 32 if with_bias else None
    layer.register_parameter("weight", torch.nn.Parameter(weight, requires_grad=False))
    layer.register_parameter("weight_scale_inv", torch.nn.Parameter(scale, requires_grad=False))
    layer.register_parameter("bias", torch.nn.Parameter(bias, requires_grad=False) if with_bias else None)
    reference_weight = dequantize(weight, scale)
    method.process_weights_after_loading(layer)
    packed_ptr = layer.weight.data_ptr()
    method.process_weights_after_loading(layer)
    if packed_ptr != layer.weight.data_ptr():
        raise RuntimeError("Repeated post-load processing changed packed storage")
    workspace = layer._marlin_projection_workspace
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if workspace.dtype != torch.int32 or workspace.numel() != sms:
        raise RuntimeError("Workspace differs from one lock per SM")

    cases = []
    for batch in _BATCHES:
        inputs = [random_normal(batch, k) / k**0.5 for _ in range(3)]
        expected = [torch.nn.functional.linear(x, reference_weight, layer.bias) for x in inputs]
        eager = [method.apply(layer, x, layer.bias) for x in inputs]
        static_x = inputs[0].clone()
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            graph_output = method.apply(layer, static_x, layer.bias)
        max_abs = max_rms_relative = 0.0
        for x, ref, result in zip(inputs, expected, eager):
            if result.shape != (batch, n) or not torch.isfinite(result).all().item():
                raise RuntimeError(f"{name} B{batch} produced wrong shape or nonfinite output")
            torch.testing.assert_close(result, ref, rtol=2e-2, atol=2e-3, msg=f"{name} B{batch}: BF16 oracle")
            diff = result.float() - ref.float()
            relative = (diff.square().mean().sqrt() / ref.float().square().mean().sqrt()).item()
            if relative > 0.01:
                raise RuntimeError(f"{name} B{batch} normalized RMS error exceeded 1%")
            max_abs = max(max_abs, diff.abs().max().item())
            max_rms_relative = max(max_rms_relative, relative)
            static_x.copy_(x)
            graph.replay()
            torch.testing.assert_close(graph_output, result, rtol=0, atol=0, msg=f"{name} B{batch}: Graph/eager")
        cases.append(dict(batch=batch, graph_replays=len(inputs), exact_graph_vs_eager=True,
                          max_abs_error=max_abs, max_relative_rms_error=max_rms_relative))
    return dict(case=name, logical_weight_shape=[n, k], packed_weight_shape=list(layer.weight.shape),
                packed_weight_bytes=layer.weight.untyped_storage().nbytes(),
                scale_bytes=layer.weight_scale_inv.untyped_storage().nbytes(),
                workspace_int32_elements=workspace.numel(), bias=with_bias, batches=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261130, type=int)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch

    from runtime.compat.minimax_sm80_marlin import load_c_ops, projection_class
    from sglang.srt.layers.quantization.mxfp8_block_convert import dequant_mxfp8_2d_to_bf16

    method_class = projection_class(**load_c_ops(args.extension))
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("Expose exactly one SM80 device for the Marlin gate")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        cases = [_case(torch, method_class, dequant_mxfp8_2d_to_bf16, case, args.seed + idx)
                 for idx, case in enumerate(_CASES)]
    receipt = dict(status="passed", scope="synthetic projection weights at selected measured TP4 shard shapes",
                   full_model_verified=False, world_size=1, seed=args.seed, sm_capability=[8, 0],
                   torch_version=torch.__version__, torch_cuda=torch.version.cuda, cases=cases)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
