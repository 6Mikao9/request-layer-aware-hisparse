"""Check MiniMax smooth Graph routing and VMM KV relocation on one SM80."""

import argparse
import json
from types import SimpleNamespace

import torch

from runtime import elastic_config as ec, elastic_device as dev
from runtime import elastic_kv as ekv, elastic_memory as em, elastic_route
from runtime.cuda_elastic_writeback_gate import bytes_equal


def gate(through):
    device = torch.device("cuda:0")
    backend = em.CudaVmmBackend(torch)
    chunk, dim, capacity, hot_slots = max(2 << 20, backend.granularity), 128, 64, 16
    row_shape = (1, dim)
    per_chunk = chunk // (dim * 2)
    hot_capacity = per_chunk + capacity
    specs = tuple(em.BufferSpec(name, dim * 2, em.SWITCHABLE, layer=0, pad_rows=1,
                               shape=row_shape, dtype="bfloat16") for name in ("k", "v"))
    layout = em.Layout(specs, chunk_bytes=chunk, max_tokens=capacity,
                       hot_rows=hot_capacity, page_tokens=capacity)
    memory = em.ElasticMemory(layout, backend, physical_chunks=4, torch=torch)
    memory.configure_base_anchors((0,))
    resident = dict(tokens=capacity, hot_rows=hot_capacity, offloaded=())
    offloaded = dict(tokens=capacity, hot_rows=hot_capacity, offloaded={0})
    memory.resize(**resident)
    views = {(0, name): dict(full=memory.view(name), resident=memory.view(name, "resident"),
                             hot=memory.view(name, "hot")) for name in ("k", "v")}
    addresses = {key: {region: view.data_ptr() for region, view in regions.items()}
                 for key, regions in views.items()}
    offsets = [memory.buffers[name].hot_offset for name in ("k", "v")]
    assert offsets == [2 * per_chunk] * 2
    assert all(memory.buffers[name].chunks[1] is None for name in ("k", "v"))

    def device_table(values, dtype=torch.int64):
        return torch.tensor(values, dtype=dtype, device=device)

    def host_buffer():
        return torch.full((capacity, *row_shape), -99, dtype=torch.bfloat16, pin_memory=True)

    backup_stream = torch.cuda.Stream(device=device)
    backup_event = torch.cuda.Event()
    host = SimpleNamespace(k_buffer=[host_buffer()], v_buffer=[host_buffer()])
    logical = torch.arange(1, 2 * hot_slots + 1, dtype=torch.int32, device=device).view(2, hot_slots)
    host_rows = logical.long() - 1
    hot_rows = logical.long() + per_chunk
    tail_rows = device_table([[per_chunk + 2 * hot_slots + 1], [per_chunk + 2 * hot_slots + 2]])
    hot_table = torch.cat((hot_rows, tail_rows), dim=1)
    host.alloc_paged_token_slots = lambda table, _, slot, start, count: table[slot, start:start + count]
    c = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=logical),
        req_to_host_pool=host_rows,
        req_to_host_pool_allocated_len=torch.full((2,), hot_slots),
        req_to_device_buffer=hot_table,
        req_device_buffer_size=[hot_slots + 1, hot_slots + 1],
        req_device_buffer_tokens=torch.arange(hot_slots, device=device, dtype=torch.int32).repeat(1, 2, 1),
        req_device_buffer_token_locs=hot_table.to(torch.int32).unsqueeze(0),
        device_buffer_size=hot_slots,
        mem_pool_host=host,
        decode_backup_stream=backup_stream,
        decode_producer_stream=None,
        _backup_done_event=backup_event,
        _has_pending_backup=False,
    )

    def wait_backup():
        if c._has_pending_backup:
            torch.cuda.current_stream(device).wait_event(backup_event)
            c._has_pending_backup = False

    c.wait_for_pending_backup = wait_backup
    mapping = torch.arange(capacity + 1, device=device) + per_chunk
    rows = ekv.MHALayers(torch, [views[0, "k"]["full"]], [views[0, "v"]["full"]], host)
    kv = ekv.ElasticKV(rows, c, layers=(0,), managed=(0,), hot_offset=offsets, offloaded=(),
                       torch=torch, device=device, through=through, mapping=mapping)
    kv.fused = elastic_route
    rt = dev.Runtime.__new__(dev.Runtime)
    rt.cfg = ec.parse(dict(schema=ec.SCHEMA, model="minimax_m3", mode="smooth",
                           layers=dict(eviction_order=[[0]]),
                           features=dict(resident_fastpath=True, stale_hits=False))).resolve((0,))
    rt.mode, rt.level, rt.decoding, rt.fill_job = "smooth", 0, False, None
    rt.capture_level = rt.capture_route = None
    rt.memory, rt.kv = memory, kv
    rt.logical = SimpleNamespace(a=SimpleNamespace(page_size=capacity), tokens=lambda: capacity)
    rt.hot = SimpleNamespace(tokens=lambda: hot_capacity)
    selectors = device_table([0, 1], torch.int64)
    raw_locations = device_table([1, 17])
    selected = device_table([[0, 0, 0], [0, 0, 0]], torch.int32)
    lengths = device_table([1, 1], torch.int32)
    inputs = {name: torch.zeros((2, *row_shape), dtype=torch.bfloat16, device=device)
              for name in ("k", "v")}
    outputs = {name: torch.empty((6, *row_shape), dtype=torch.bfloat16, device=device)
               for name in inputs}
    graphs, modes = {}, []
    capture_pool = torch.cuda.graph_pool_handle()

    def forward():
        with rt.decode_context():
            store_rows, store_view = dev._store_target(0, raw_locations)
            generic = rt.smooth_route(0)
            assert store_view == ("full" if generic else "resident")
            if generic:
                masked, resident_rows, reads = kv.smooth_select(0, selectors, lengths, selected)
                # Stand-in for stock swap output. The real K/V is already
                # warmed to these hot locations by ElasticKV.warm.
                topk = masked.long().clamp(min=0)
                hot_selected = hot_rows[selectors[:, None], topk].to(torch.int32)
                read_rows = kv.merge(hot_selected, resident_rows, reads).flatten().long()
            else:
                read_rows = logical[selectors[:, None], selected.long()].flatten().long()
            for name in ("k", "v"):
                cache = dev._view(0, name)
                assert cache.data_ptr() == addresses[0, name][store_view]
                cache.index_copy_(0, store_rows, inputs[name])
                torch.index_select(cache, 0, read_rows, out=outputs[name])

    def capture(_runner):
        key = rt.graph_key(2)
        warmup = torch.cuda.Stream(device=device)
        warmup.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(warmup):
            forward()
        torch.cuda.current_stream(device).wait_stream(warmup)
        backend.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=capture_pool):
            forward()
        graphs[key] = graph

    def pattern(slot, position, name):
        base = torch.arange(dim, dtype=torch.float32).view(row_shape) % 5
        value = 13 * (slot + 1) + position
        return (base + value if name == "k" else -base - value - 7).to(torch.bfloat16)

    def expected(slot, length, name):
        return torch.stack([pattern(slot, pos, name) for pos in range(length)])

    stores = {"k": host.k_buffer[0], "v": host.v_buffer[0]}
    history = [2, 3]
    rt.st = {"stock_capture": capture}
    original_state = dev._STATE
    dev._STATE = dict(runtime=rt, views=views)
    try:
        rt.precapture_smooth(None)
        assert sorted(key[1] for key in graphs) == ["generic", "resident"]
        for slot, length in enumerate(history):
            for name, store in stores.items():
                store[host_rows[slot, :length].cpu()] = expected(slot, length, name)
            kv.fill_request(slot, length, host_rows[slot])

        def step():
            key = rt.graph_key(2)
            if rt.level:
                assert key[1] == "generic" and all(memory.buffers[name].chunks[1] is not None for name in inputs)
            else:
                assert key[1] == "resident" and all(memory.buffers[name].chunks[1] is None for name in inputs)
            raw_locations.copy_(logical[selectors, history])
            selected.copy_(device_table([[0, pos - 1, pos] for pos in history], torch.int32))
            lengths.copy_(device_table([pos + 1 for pos in history], torch.int32))
            kv.forward_begins()
            kv.decode_begins((0, 1), [pos + 1 for pos in history])
            for name in inputs:
                inputs[name].copy_(torch.stack([pattern(slot, pos, name) for slot, pos in enumerate(history)]))
            graphs[key].replay()
            modes.append(key[1])
            for name, output in outputs.items():
                bytes_equal(output, torch.stack([pattern(slot, pos, name)
                                                  for slot, tail in enumerate(history)
                                                  for pos in (0, tail - 1, tail)]))
            kv.write_through((0, 1), history, host_rows[selectors, history])
            wait_backup()
            backend.synchronize()
            history[:] = [pos + 1 for pos in history]

        for target in (0, 1, 0, 1, 0):
            if target != rt.level:
                kv.flush_newest((0,))
                backend.synchronize()
                for slot, length in enumerate(history):
                    for name, store in stores.items():
                        bytes_equal(store[host_rows[slot, :length].cpu()], expected(slot, length, name))
                maps = memory.resize(**(offloaded if target else resident), keep_stale=False)
                assert maps["mapped"] == maps["unmapped"] == len(specs)
                if target:
                    kv.warm((0,), source="host")
                else:
                    rt.fill_job = object()
                    assert rt.graph_key(2)[1] == "generic"
                    kv.begin_fill((0,))
                    assert kv.fill((0,)) == 0
                backend.synchronize()
                kv.set_modes({0} if target else ())
                rt.level, rt.fill_job = target, None
                memory.check()
            step()
        assert modes == ["resident", "generic", "resident", "generic", "resident"]
        for slot, length in enumerate(history):
            locations = kv.resident_rows(0, slot, 0, length)
            for name in inputs:
                bytes_equal(views[0, name]["full"][locations], expected(slot, length, name))
        for key, regions in views.items():
            assert {name: tensor.data_ptr() for name, tensor in regions.items()} == addresses[key]
    finally:
        backend.synchronize()
        dev._STATE = original_state
    return dict(write_through=through, graph_modes=modes, remaps=4,
                cuda_route_kernels=True, stable_kv_addresses=True, checked_k_and_v=True,
                full_model_tested=False, attention_tested=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-through", choices=("true", "false", "both"), default="both")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires exactly one visible SM80 CUDA device")
    modes = (True, False) if args.write_through == "both" else (args.write_through == "true",)
    print(json.dumps(dict(gate="smooth-resident-graph-correctness",
                          results=[gate(through) for through in modes]), indent=2))


if __name__ == "__main__":
    main()
