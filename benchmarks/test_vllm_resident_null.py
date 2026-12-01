"""CPU check of the pinned MiniMax residency resolver's call boundary."""

import ast
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import vllm_minimax_host as host


def resolver(
    host_cache, hot_cache, hot_block_table, global_indices, hot_indices,
    device_global_indices, lru_slots, request_state_indices, region_stride,
    miss_mask, stats, attention_indices, attention_block_stride, request_ids,
    source_block_table, source_block_size, logical_block_size,
    resolved_global_indices, valid_counts, swap_host_physical_rows,
    swap_device_physical_rows, swap_counts, resident_block_table,
    resident_block_size, resident_null_block,
):
    return locals()


def resolver_call(source):
    method, = [
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.FunctionDef) and node.name == "_resolve_residency"
    ]
    call, = [
        node for node in ast.walk(method)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "hisparse_resolve_residency"
    ]
    return call


def run_call(call, *, resident_present):
    class RequestIds:
        def __getitem__(self, index):
            assert index == slice(None, 2)
            return SimpleNamespace(contiguous=lambda: self)

    ns = SimpleNamespace
    torch = ns(ops=ns(_C_cache_ops=ns(hisparse_resolve_residency=resolver)))
    variables = {
        name: object() for name in inspect.signature(resolver).parameters
    }
    variables.update(
        torch=torch,
        self=ns(hot_block_table=object(), region_stride=256, logical_block_size=128),
        hot=ns(cache=object(), attention_block_stride=128),
        group=ns(device_global_indices=object(), lru_slots=object(), swap_stats=object()),
        resident=ns(block_table=object(), view=ns(block_size=64)) if resident_present else None,
        topk_indices=object(),
        device_topk_rows=object(),
        physical_topk_indices=object(),
        req_id_per_token=RequestIds(),
        num_tokens=2,
        block_table=object(),
        source_block_size=128,
        valid_topk_counts=object(),
    )
    args = tuple(eval(compile(ast.Expression(arg), "<resolver argument>", "eval"), variables)
                 for arg in call.args)
    return variables, args, eval(compile(ast.Expression(call), "<resolver call>", "eval"), variables)


@pytest.mark.parametrize("resident_present", [True, False])
def test_pinned_runtime_resolver_binding(resident_present):
    root = Path(os.environ.get(
        "R29_PD_SOURCE",
        Path.home() / ".cache" / "hisparse-anomaly-source-20261130",
    ))
    path = root.joinpath(*host.RUNTIME.split(".")).with_suffix(".py")
    if not path.is_file():
        pytest.skip("pinned r29 runtime source is required")
    # read_text normalizes the Windows checkout's CRLF to the pinned LF bytes.
    source = path.read_text(encoding="utf-8")
    original = resolver_call(source)
    patched = resolver_call(host.patch(host.RUNTIME, source.encode("utf-8")))
    assert [ast.dump(arg) for arg in patched.args] == [
        ast.dump(arg) for arg in original.args[:-1]
    ]
    assert [kw.arg for kw in patched.keywords] == ["resident_null_block"]

    variables, args, bound = run_call(patched, resident_present=resident_present)
    assert tuple(bound.values())[:-1] == args
    assert bound["source_block_table"] is variables["block_table"]
    assert bound["source_block_size"] == 128
    assert bound["logical_block_size"] == 128
    assert bound["resident_block_table"] is (
        variables["resident"].block_table if resident_present else None
    )
    assert bound["resident_block_size"] == (64 if resident_present else 0)
    assert bound["resident_null_block"] == 0
