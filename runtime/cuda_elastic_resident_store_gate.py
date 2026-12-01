"""Check native MiniMax fused storage against elastic resident VMM views on SM80."""

import argparse
import json
from types import SimpleNamespace

import torch

from runtime import elastic_device as dev, elastic_kv as ekv, elastic_memory as em
from runtime.cuda_elastic_writeback_gate import bytes_equal


def check(index_v_enabled):
    from sglang.kernels.ops.kvcache.minimax_store_kv_index import store_kv_index
    from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

    device, dtype = torch.device("cuda:0"), torch.bfloat16
    backend = em.CudaVmmBackend(torch)
    dim, count = 128, 16
    specs = tuple(em.BufferSpec(name, dim * 2, em.SWITCHABLE, layer=0,
                               shape=(1, dim), dtype="bfloat16") for name in ("k", "v"))
    layout = em.Layout(specs, chunk_bytes=max(2 << 20, backend.granularity), max_tokens=count,
                       hot_rows=count, page_tokens=count)
    memory = em.ElasticMemory(layout, backend, physical_chunks=4, torch=torch)
    memory.configure_base_anchors((0,))
    memory.resize(tokens=count, hot_rows=count, offloaded=())
    views = {(0, name): {kind: memory.view(name, kind) for kind in ("resident", "hot")}
             for name in ("k", "v")}
    dest = [views[0, name]["resident"] for name in ("k", "v")]
    for name in ("k", "v"):
        views[0, name]["hot"][:count].fill_(-79)
    dest += [torch.zeros_like(dest[0]) for _ in range(1 + index_v_enabled)]
    ref = [torch.zeros_like(tensor) for tensor in dest]
    pool_dtype = SimpleNamespace(dtype=dtype, store_dtype=dtype, head_dim=dim, head_num=1,
                                 kv_cache_layout="nhd")
    pool = SimpleNamespace(main_pool=pool_dtype, index_k_pool=pool_dtype, index_kv_pool=pool_dtype,
                           use_minimax_fused_kv_index_store=True, _wait_for_layer=lambda _: None,
                           get_index_k_buffer=lambda _: dest[2],
                           get_index_kv_buffer=lambda _: (dest[2], dest[3]))
    pool._can_fuse_kv_index_store = MiniMaxSparseKVPool._can_fuse_kv_index_store.__get__(pool)
    rt = SimpleNamespace(cfg=SimpleNamespace(features={"resident_fused_store": True}),
                         smooth_route=lambda _: False, layer_mode=lambda _: ekv.RESIDENT)
    state = dev._STATE
    layer = SimpleNamespace(layer_id=0)
    loc = torch.tensor([1, 6], dtype=torch.int64, device=device)
    pattern = torch.arange(2 * dim, dtype=torch.float32, device=device).view(2, 1, dim) % 13
    source = [(pattern + bias).to(dtype) for bias in (5, 30, 63, 97)]

    def fused_candidate():
        assert dev._resident_fused_store(
            pool, layer, loc, source[0], source[1], source[2], source[3] if index_v_enabled else None
        )

    def compare():
        store_kv_index(source[0].flatten(1), source[1].flatten(1), ref[0].flatten(1),
                       ref[1].flatten(1), source[2].flatten(1), ref[2].flatten(1),
                       source[3].flatten(1) if index_v_enabled else None,
                       ref[3].flatten(1) if index_v_enabled else None, loc,
                       num_kv_heads=1, head_bytes=dim * 2)
        for actual, expected in zip(dest, ref):
            bytes_equal(actual, expected)
        for name in ("k", "v"):
            hot = views[0, name]["hot"][:count]
            bytes_equal(hot, torch.full_like(hot, -79))

    dev._STATE = dict(runtime=rt, eligible=(0,), views=views)
    try:
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup):
            fused_candidate()
        torch.cuda.current_stream(device).wait_stream(warmup)
        backend.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fused_candidate()
        graph.replay()
        compare()
        loc.copy_(torch.tensor([3, 13], device=device))
        for tensor in source:
            tensor.add_(2)
        graph.replay()
        compare()
    finally:
        backend.synchronize()
        dev._STATE = state
    return dict(index_v=index_v_enabled, graph_replays=2, native_bytes_matched=True, hot_unchanged=True)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires exactly one visible SM80 CUDA device")
    print(json.dumps(dict(gate="resident-fused-store-correctness", full_model_tested=False,
                          results=[check(index_v) for index_v in (False, True)]), indent=2))


if __name__ == "__main__":
    main()
