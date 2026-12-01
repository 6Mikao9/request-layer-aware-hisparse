"""Single-SM80 native K-only pool / CUDA VMM backing gate, not model performance."""

import json


def run(native_parent=False):
    import torch
    from sglang.srt.mem_cache import memory_pool as native
    from runtime.elastic_device import Factory
    from runtime.minimax_index_vmm import pool_class

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("requires exactly one SM80 GPU")
    torch.cuda.set_device(0)
    page, size, layers = 128, 16384, (3, 4, 5)
    if native_parent:
        from runtime import elastic_device as dev, elastic_config as ec
        cfg = ec.parse(dict(schema=ec.SCHEMA, model="minimax_m3", mode="steady",
                            layers=dict(eviction_order=[[v] for v in layers]),
                            features=dict(index_vmm=True)))
        state = dict(config=cfg, chunk_bytes=2 << 20, patched=[])
        dev._minimax_pool(state, torch)
        try:
            parent = native.MiniMaxSparseKVPool(
                size=size, page_size=page, dtype=torch.bfloat16, head_num=1, head_dim=128,
                idx_head_dim=128, dense_layer_ids=[], sparse_layer_ids=list(layers), device="cuda",
                disable_value_sparse_layer_ids=list(layers), start_layer=3, end_layer=6,
                enable_hisparse=True, host_to_device_ratio=2)
        finally:
            dev._restore(state)
        index, memory, chunks = parent.index_k_pool, state["memory"], state["physical_chunks"]
    else:
        factory = Factory.tokens(dict(chunk_bytes=2 << 20), torch, size=size, ratio=2, page=page, layers=layers)
        for part in ("k", "v"):
            for layer in layers:
                factory.buffer(part, layer, (1, 128), torch.bfloat16)
        cls = pool_class(native, factory, torch)
        index = cls(size * 2, page, torch.bfloat16, 1, 128, len(layers), "cuda", False)
        chunks = factory.seal()
        memory = factory.memory
    memory.resize(tokens=8192, hot_rows=page, offloaded=())
    tensors = [index.get_key_buffer(i) for i in range(len(layers))]
    pointers = [t.data_ptr() for t in tensors]
    loc = torch.tensor([129, 8000], device="cuda")
    values = torch.full((2, 1, 128), 5, device="cuda", dtype=torch.bfloat16)
    for i in range(len(layers)):
        index.set_k_buffer(i, loc, values)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for tensor in tensors:
            tensor.index_select(0, loc)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [tensor.index_select(0, loc) for tensor in tensors]
    records = []

    def check(stage):
        graph.replay()
        for value in outputs:
            torch.testing.assert_close(value, values, rtol=0, atol=0)
        memory.check()
        assert pointers == [t.data_ptr() for t in tensors]
        records.append(dict(stage=stage, logical_rows=memory.tokens,
                            mapped_chunks=memory.used_chunks, free_chunks=memory.free_chunks))

    check("initial")
    memory.resize(tokens=24576, hot_rows=page, offloaded=set(layers), keep_stale=False)
    check("grown_and_main_offloaded")
    tail = torch.tensor([24000], device="cuda")
    for i in range(len(layers)):
        index.set_k_buffer(i, tail, values[:1])
        # Simulate the native index compaction mover before shrinking backing.
        tensors[i][129] = tensors[i][24000]
    memory.resize(tokens=8192, hot_rows=page, offloaded=(), keep_stale=False)
    check("compacted_and_shrunk")
    assert all(memory.buffers[f"index_k{layer}"].chunks[2] is None for layer in layers)
    memory.resize(tokens=24576, hot_rows=page, offloaded=set(layers), keep_stale=False)
    for i in range(len(layers)):
        index.set_k_buffer(i, tail, values[:1])
        torch.testing.assert_close(tensors[i].index_select(0, tail), values[:1], rtol=0, atol=0)
    check("regrown")
    return dict(scope="native K-only constructor/store/getter plus CUDA Graph gather; no model timing",
                device=torch.cuda.get_device_name(0), graph_replays=4, layers=list(layers),
                native_parent_constructor=native_parent,
                index_virtual_rows=size * 2 + page, physical_chunks=chunks,
                physical_bytes=chunks * memory.layout.chunk, checks=records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-parent", action="store_true")
    print(json.dumps(run(parser.parse_args().native_parent), sort_keys=True))
