"""Exercise the real pinned connector-to-worker reset handoff on CPU."""

import ast
from dataclasses import dataclass
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from benchmarks import vllm_minimax_host as host


@pytest.fixture
def patched_symbols(monkeypatch):
    monkeypatch.setenv("VLLM_HMA_LIFETIME_RESET", "1")
    monkeypatch.delenv("VLLM_HISPARSE_DEBUG_REQUESTS", raising=False)
    root = Path(os.environ.get(
        "R29_PD_SOURCE", Path.home() / ".cache" / "hisparse-anomaly-source-20261130"
    ))
    scope = {
        "dataclass": dataclass,
        "KVConnectorMetadata": object,
        "os": os,
        "current_stream": lambda: NS(wait_event=Mock()),
        "_flatten_row_mirrors": Mock(return_value=()),
    }
    for name, symbols in (
        (host.CONNECTOR, {"HiSparseConnectorMetadata", "build_connector_meta"}),
        (host.WORKER, {"start_step"}),
    ):
        path = root.joinpath(*name.split(".")).with_suffix(".py")
        if not path.is_file():
            pytest.skip("pinned r29 connector and worker sources required")
        source = host.patch(name, path.read_text(encoding="utf-8").encode("utf-8"))
        tree = ast.parse(source)
        selected = [node for node in ast.walk(tree) if isinstance(
            node, (ast.FunctionDef, ast.ClassDef)
        ) and node.name in symbols and (
            node.name != "build_connector_meta" or any(
                isinstance(child, ast.Name) and child.id == "HiSparseConnectorMetadata"
                for child in ast.walk(node)
            )
        )]
        assert {node.name for node in selected} == symbols
        assert len(selected) == len(symbols)
        module = ast.Module(body=ast.parse("from __future__ import annotations").body + selected,
                            type_ignores=[])
        exec(compile(module, str(path), "exec"), scope)
    return scope


@pytest.fixture
def handoff(patched_symbols):
    runtimes = [Mock(), Mock()]
    worker = NS(
        host_write_event=object(), host_write_events=(object(), object()),
        _next_host_write_event=0, _slot_mapping_staging=None, cache_handles=[],
        _pending_invalid_block_ids=[], leader_runtimes=runtimes,
        _release_completed_dma_descriptors=Mock(), _set_row_mirrors=Mock(),
        _clear_forward_mirror_state=Mock(), _copy_host_blocks=Mock(),
        _submit_transfers=Mock(), set_request_state_indices=Mock(),
    )

    def dispatch(*, new=(), cached=(), resumed=(), finished=(), ids=None,
                 mapping=None, steps=1, mirror=()):
        connector = NS(async_speculative=False, draft_kv_lookahead=0, coordinator=NS(
            host_group_id=0, take_block_table_updates=lambda: None,
            build_offload_command=lambda: None, build_row_mirrors=lambda _: mirror,
            all_context_pages_resident=lambda _: False,
        ))
        output = NS(
            scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=128, block_ids=([2],))
                                for rid in new],
            scheduled_cached_reqs=NS(req_ids=cached, new_block_ids=[None] * len(cached),
                                     num_computed_tokens=[128] * len(cached),
                                     resumed_req_ids=set(resumed)),
            num_scheduled_tokens={rid: steps for rid in (*new, *cached)},
            finished_req_ids=set(finished), kv_cache_block_copies=None,
        )
        meta = patched_symbols["build_connector_meta"](connector, output)
        assert isinstance(meta, patched_symbols["HiSparseConnectorMetadata"])
        indices = None if mapping is None else torch.tensor(mapping, dtype=torch.int32)
        patched_symbols["start_step"](worker, meta, indices, ids)
        return meta

    return dispatch, worker


def reset_rows(worker):
    results = [
        [call.args[0].tolist() for call in runtime.reset_request_state_indices.call_args_list]
        for runtime in worker.leader_runtimes
    ]
    assert results[0] == results[1]
    return results[0]


def test_import_decode_chunk_reorder_and_slot_reuse(handoff):
    dispatch, worker = handoff
    first = dispatch(new=("import", "prefill"), ids=["prefill", "import"], mapping=[7, 3])
    assert set(first.state_reset_ids) == {"import", "prefill"}
    assert first.row_mirrors == {"import": (), "prefill": ()}
    assert reset_rows(worker) == [[7, 3]]

    decode = dispatch(cached=("import", "prefill"), ids=["import", "prefill"],
                      mapping=[3, 7], mirror=(object(),))
    assert all(decode.row_mirrors.values())
    assert decode.state_reset_ids == ()
    dispatch(cached=("prefill",), ids=["prefill"], mapping=[7], steps=8, mirror=(object(),))
    assert reset_rows(worker) == [[7, 3]]

    meta = dispatch(new=("replacement",), cached=("import",), finished=("prefill",),
                    ids=["import", "replacement"], mapping=[3, 7])
    assert meta.state_finished_ids == ("prefill",)
    dispatch(new=("import",), finished=("import",), ids=["import"], mapping=[3])
    dispatch(cached=("replacement", "import"), resumed=("replacement",),
             ids=["import", "replacement"], mapping=[3, 7])
    assert reset_rows(worker) == [[7, 3], [7], [3], [7]]
    assert worker.set_request_state_indices.call_args.args[0].tolist() == [3, 7]
    assert worker._pending_invalid_block_ids == [2, 2, 2, 2]


def test_pending_reset_waits_for_mapping_and_finished_cancels(handoff):
    dispatch, worker = handoff
    dispatch(new=("pending", "cancelled"))
    assert worker._hma_pending_state_resets == {"pending", "cancelled"}
    dispatch(cached=("other",), finished=("cancelled",), ids=["other"], mapping=[2])
    assert worker._hma_pending_state_resets == {"pending"}
    assert reset_rows(worker) == []
    dispatch(cached=("pending", "other"), ids=["other", "pending"], mapping=[2, 9])
    assert worker._hma_pending_state_resets == set()
    assert reset_rows(worker) == [[9]]
