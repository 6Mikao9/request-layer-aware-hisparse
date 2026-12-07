"""Run the pinned scheduler init/import/mirror methods on CPU with isolated block allocations."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

from benchmarks.vllm_dsv4_abi import patched
from benchmarks.vllm_dsv4_pd import check_source


def methods(text, classname, names, namespace):
    original = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.ClassDef) and n.name == classname
    )
    functions = [
        n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    subset = ast.ClassDef(
        name=classname, bases=[], keywords=[], body=functions, decorator_list=[]
    )
    tree = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__", names=[ast.alias(name="annotations")], level=0
                ),
                subset,
            ],
            type_ignores=[],
        )
    )
    exec(compile(tree, classname, "exec"), namespace)
    return namespace[classname]


def verify(root):
    check_source(Path(root))
    coordinator = Path(root) / "v1/core/hisparse_coordinator.py"
    managers = Path(root) / "v1/core/single_type_kv_cache_manager.py"
    ns = dict(
        cdiv=lambda n, d: (n + d - 1) // d,
        os=os,
        HiSparseHotManager=type("Hot", (), {}),
        HiSparseResidentSpec=type("Spec", (), {}),
        KVCacheGroupRole=NS(HISPARSE_SOURCE="source"),
        get_unique_kv_cache_group_id=lambda config, role: 0,
        SparseKVRowMirror=NS,
    )
    manager = methods(
        managers.read_bytes(),
        "HiSparseResidentManager",
        {"get_num_host_import_blocks_to_allocate", "allocate_host_import_blocks"},
        ns,
    )()
    c = methods(
        patched("vllm.v1.core.hisparse_coordinator", coordinator.read_bytes()),
        "HiSparseCoordinator",
        {"__init__", "build_row_mirrors", "_build_native_c4_mirrors"},
        ns,
    )
    manager.block_size = 64
    manager._null_block = NS(block_id=0, is_null=True)
    manager._record_new_block_ids = False
    manager.req_to_blocks = {"test": []}
    manager.block_pool = NS(get_new_blocks=lambda n: [NS(block_id=7, is_null=False)])
    host = NS(block_size=512, req_to_blocks={"test": [NS(block_id=5, is_null=False)]})
    cfg = NS(
        hisparse_host_num_blocks=32,
        kv_cache_groups=[
            NS(kv_cache_spec=None, block_pool_id=None),
            NS(kv_cache_spec=ns["HiSparseResidentSpec"](), block_pool_id=0),
        ],
    )
    coord = c(cfg, (host, manager), 65536)
    if (manager.block_size, coord.pages_per_host_block) != (256, 2):
        raise ValueError("wrong scheduler token or host-page unit")
    assert (
        manager.get_num_host_import_blocks_to_allocate("test", 260, 0, 259, True) == 1
    )
    manager.allocate_host_import_blocks("test", 0, 259, True)
    assert [b.block_id for b in manager.req_to_blocks["test"]] == [0, 7]
    mirrors = coord.build_row_mirrors([("test", 259, 4)])
    assert [(m.source_starts, m.destination_start, m.num_rows) for m in mirrors] == [
        ((7 * 64,), 5 * 128 + 64, 1)
    ]
    return dict(
        raw_length=259,
        states=64,
        tail_block=7,
        native_mirror_destination=mirrors[0].destination_start,
    )


if __name__ == "__main__":
    import argparse, json

    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    print(json.dumps(verify(p.parse_args().source)))
