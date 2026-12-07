"""Single-SM80 steady writeback correctness gate, without model serving."""

import argparse
from hashlib import sha256
import json
from types import SimpleNamespace

import torch

from runtime import elastic_kv as ekv
from runtime import elastic_memory as em


def bytes_equal(actual, expected):
    torch.testing.assert_close(
        actual.contiguous().view(torch.uint8).cpu(),
        expected.contiguous().view(torch.uint8).cpu(),
        rtol=0,
        atol=0,
    )


def gate(through, *, empty_host=False, skip_empty=False):
    device = torch.device("cuda:0")
    backend = em.CudaVmmBackend(torch)
    dim, hot, width = (128, 128, 512) if empty_host else (128, 8, 64)
    hot_capacity = 2 * (hot + 1) + 1 if empty_host else 32
    shape = (1, dim)
    specs = [
        em.BufferSpec(name, dim * 2, em.SWITCHABLE, layer=0, pad_rows=1,
                      shape=shape, dtype="bfloat16")
        for name in ("k", "v")
    ]
    layout = em.Layout(specs, chunk_bytes=backend.granularity, max_tokens=2 * width,
                       hot_rows=hot_capacity, page_tokens=1)
    memory = em.ElasticMemory(layout, backend, physical_chunks=2, torch=torch)
    resident_state = dict(tokens=2 * width, hot_rows=hot_capacity, offloaded=())
    hot_state = dict(tokens=2 * width, hot_rows=hot_capacity, offloaded={0})
    memory.resize(**resident_state)
    k, v = (memory.view(name) for name in ("k", "v"))
    offset = memory.buffers["k"].hot_offset

    def host_buffer():
        return torch.full((2 * width, *shape), -99, dtype=torch.bfloat16, pin_memory=True)

    def row_table():
        return torch.arange(2 * width, device=device).view(2, width)

    host = SimpleNamespace(k_buffer=[host_buffer()], v_buffer=[host_buffer()])
    host.alloc_paged_token_slots = lambda table, _, slot, start, count: table[slot, start:start + count]
    if empty_host:
        from runtime.empty_host_gate_fixture import make_host
        host = make_host(torch, host.k_buffer[0], host.v_buffer[0])
    hot_rows = torch.arange(1, 2 * (hot + 1) + 1, device=device).view(2, hot + 1)
    backup = torch.cuda.Stream(device=device)
    event = torch.cuda.Event()
    c = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=(row_table().flip(1) if empty_host else row_table())),
        req_to_host_pool=(torch.full_like(row_table(), -1) if empty_host else row_table()),
        req_to_host_pool_allocated_len=torch.full((2,), 0 if empty_host else width),
        req_to_device_buffer=hot_rows,
        req_device_buffer_size=[hot + 1, hot + 1],
        req_device_buffer_tokens=torch.arange(hot, device=device, dtype=torch.int32).repeat(1, 2, 1),
        req_device_buffer_token_locs=hot_rows.to(torch.int32).unsqueeze(0),
        device_buffer_size=hot,
        mem_pool_host=host,
        decode_backup_stream=backup,
        decode_producer_stream=None,
        _backup_done_event=event,
        _has_pending_backup=False,
    )

    def wait_backup():
        if c._has_pending_backup:
            torch.cuda.current_stream(device).wait_event(event)
            c._has_pending_backup = False

    c.wait_for_pending_backup = wait_backup
    kv = ekv.ElasticKV(ekv.MHALayers(torch, [k], [v], host), c, layers=(0,), managed=(0,),
                       hot_offset=(offset,), offloaded=(), torch=torch, device=device, through=through)
    histories = {}
    reservations = []

    def pair(uid, position):
        if empty_host:
            values = torch.arange(dim, dtype=torch.float32).view(shape) % 251
            values[0, :4] = torch.tensor([uid, position % 256, position // 256, 0])
            other = -values.clone()
            other[0, 3] = 1
            return values.to(torch.bfloat16), other.to(torch.bfloat16)
        features = torch.arange(dim, dtype=torch.float32).view(shape) % 7
        return (
            (features + uid * 13 + position).to(torch.bfloat16),
            (-features - uid * 17 - position).to(torch.bfloat16),
        )

    def history(slot):
        uid, length = histories[slot]
        pairs = [pair(uid, pos) for pos in range(length)]
        return tuple(torch.stack(rows) for rows in zip(*pairs))

    def admit(slot, uid, length):
        histories[slot] = uid, length
        if empty_host:
            host.alloc_paged_token_slots(c.req_to_host_pool, c.req_to_host_pool_allocated_len, slot, 0, length)
        rows = c.req_to_host_pool[slot, :length].cpu()
        expected_k, expected_v = history(slot)
        host.k_buffer[0][rows] = expected_k
        host.v_buffer[0][rows] = expected_v
        kv.fill_request(slot, length, c.req_to_host_pool[slot])

    def check_host():
        backend.synchronize()
        for slot, (_, length) in histories.items():
            rows = c.req_to_host_pool[slot, :length].cpu()
            for actual, expected in zip((host.k_buffer[0][rows], host.v_buffer[0][rows]), history(slot)):
                bytes_equal(actual, expected)

    def check_resident():
        for slot, (_, length) in histories.items():
            rows = kv.resident_rows(0, slot, 0, length)
            for actual, expected in zip((k[rows], v[rows]), history(slot)):
                bytes_equal(actual, expected)

    store_rows = torch.empty(2, device=device, dtype=torch.long)
    in_k = torch.empty((2, *shape), device=device, dtype=torch.bfloat16)
    in_v = torch.empty_like(in_k)
    out_k, out_v = torch.empty_like(in_k), torch.empty_like(in_v)
    graphs = {}
    graph_replays = {"resident": 0, "offloaded": 0}

    def write_and_read():
        k.index_copy_(0, store_rows, in_k)
        v.index_copy_(0, store_rows, in_v)
        torch.index_select(k, 0, store_rows, out=out_k)
        torch.index_select(v, 0, store_rows, out=out_v)

    skip_backup = set()

    def step(mode):
        slots = sorted(histories)
        backup_slots = [slot for slot in slots if slot not in skip_backup]
        skip_backup.clear()
        if backup_slots:
            records = [histories[slot][1] - 1 for slot in backup_slots]
            before = len(host.calls) if empty_host else None
            crossing = (sum(record == int(c.req_to_host_pool_allocated_len[slot])
                            for slot, record in zip(backup_slots, records)) if empty_host else None)
            used = skip_empty and kv.try_reserve_without_writeback(backup_slots, records)
            if not used:
                destinations = torch.cat([host.alloc_paged_token_slots(
                    c.req_to_host_pool, c.req_to_host_pool_allocated_len, slot, record, 1)
                    for slot, record in zip(backup_slots, records)]) if empty_host else c.req_to_host_pool[backup_slots, records]
                kv.write_through(backup_slots, records, destinations)
            if empty_host:
                assert len(host.calls)-before == (crossing if used else len(backup_slots))
                reservations.append(dict(used=bool(used), records=records,
                                         native_calls=len(host.calls)-before,
                                         host_map_sha256=sha256(c.req_to_host_pool.cpu().numpy().tobytes()).hexdigest(),
                                         allocated=c.req_to_host_pool_allocated_len.tolist()))
            # The synthetic graph can reuse the long request's one tail row
            # immediately. Fence its previous writeback before doing so.
            wait_backup()
        kv.forward_begins()
        positions = [histories[slot][1] for slot in slots]
        new_lengths = [position + 1 for position in positions]
        kv.decode_begins(slots, new_lengths)
        if mode == "resident":
            rows = c.req_to_token_pool.req_to_token[slots, positions] + offset
        else:
            rows = hot_rows[slots, [min(position, hot) for position in positions]]
        store_rows.copy_(rows)
        expected_k, expected_v = (torch.stack(sequence) for sequence in zip(
            *(pair(histories[slot][0], pos) for slot, pos in zip(slots, positions))
        ))
        in_k.copy_(expected_k)
        in_v.copy_(expected_v)
        if mode not in graphs:
            warmup = torch.cuda.Stream(device=device)
            warmup.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(warmup):
                write_and_read()
            torch.cuda.current_stream(device).wait_stream(warmup)
            backend.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                write_and_read()
            graphs[mode] = graph
        graphs[mode].replay()
        graph_replays[mode] += 1
        bytes_equal(out_k, expected_k)
        bytes_equal(out_v, expected_v)
        for slot, length in zip(slots, new_lengths):
            histories[slot] = histories[slot][0], length

    def offload():
        wait_backup()
        backend.synchronize()
        kv.flush_newest((0,))
        check_host()
        assert memory.plan(**hot_state, protect=(0,)) is None, "gate must force host warm"
        changes = memory.resize(**hot_state)
        assert changes["reclaimed"] == len(specs), "resident mappings must be reclaimed before warming"
        kv.warm((0,), source="host")
        for slot, (_, length) in histories.items():
            positions = list(range(min(hot, length)))
            if length > hot:
                positions.append(length - 1)
            warm_rows = hot_rows[slot, :len(positions)]
            for actual, expected in zip((k[warm_rows], v[warm_rows]), history(slot)):
                bytes_equal(actual, expected[positions])
        kv.set_modes({0})
        memory.check()

    def backfill():
        wait_backup()
        backend.synchronize()
        kv.flush_newest((0,))
        check_host()
        memory.resize(**resident_state, keep_stale=False)
        kv.begin_fill((0,))
        assert kv.fill((0,)) == 0
        kv.set_modes(())
        memory.check()
        check_resident()

    initial_short = 126 if empty_host else 2
    admit(0, 1, initial_short)
    admit(1, 2, 255 if empty_host else hot + 3)
    skip_backup.update((0, 1))
    for _ in range(4 if empty_host else 3):
        step("resident")
    wait_backup()
    backend.synchronize()
    # The first resident decode row should only be mirrored when configured.
    probe = int(c.req_to_host_pool[0, initial_short])
    expected_k, expected_v = pair(1, initial_short)
    for cache, expected in zip((host.k_buffer[0], host.v_buffer[0]), (expected_k, expected_v)):
        if not through:
            expected = torch.full_like(expected, -99)
        bytes_equal(cache[probe], expected)

    if empty_host:
        # Audit every byte before the first flush could hide an unintended write.
        expected_parts = [torch.full_like(buf, -99) for buf in (host.k_buffer[0], host.v_buffer[0])]
        for slot, prompt in ((0, initial_short), (1, 255)):
            stop = histories[slot][1] - 1 if through else prompt
            rows = c.req_to_host_pool[slot, :stop].cpu()
            for target, expected in zip(expected_parts, history(slot)):
                target[rows] = expected[:stop]
        for actual, expected in zip((host.k_buffer[0], host.v_buffer[0]), expected_parts):
            bytes_equal(actual, expected)
        if skip_empty and not through:
            assert kv.hosted == {0: initial_short, 1: 255}, "empty backup advanced host durability watermark"

    offload()
    step("offloaded")
    step("offloaded")
    previous = histories[1][1] - 2
    probe = int(c.req_to_host_pool[1, previous])
    for cache, expected in zip((host.k_buffer[0], host.v_buffer[0]), pair(2, previous)):
        bytes_equal(cache[probe], expected)
    backfill()
    step("resident")
    wait_backup()
    backend.synchronize()
    kv.finished(0)
    if empty_host:
        old_host_rows = c.req_to_host_pool[0, :int(c.req_to_host_pool_allocated_len[0])].cpu()
        c.req_to_host_pool[0].fill_(-1)
        c.req_to_host_pool_allocated_len[0] = 0
        c.req_to_token_pool.req_to_token[0].copy_(c.req_to_token_pool.req_to_token[0].roll(128))
    else:
        host.k_buffer[0][:width].fill_(-99)
        host.v_buffer[0][:width].fill_(-99)
    admit(0, 3, initial_short)
    if empty_host:
        new_host_rows = c.req_to_host_pool[0, :int(c.req_to_host_pool_allocated_len[0])].cpu()
        assert not torch.isin(new_host_rows, old_host_rows).any(), "slot reuse must use different host pages"
    skip_backup.add(0)
    for _ in range(4 if empty_host else 1):
        step("resident")
    offload()
    step("offloaded")
    wait_backup()
    backend.synchronize()
    result = dict(write_through=through, transitions=[0, 1, 0, 1], graph_replays=graph_replays,
                  host_forced_warm=True, slot_reused=True, checked_k_and_v=True)
    if empty_host:
        result.update(skip_empty_host_writeback=skip_empty, reservations=reservations,
                      all_host_bytes_checked_before_first_flush=True,
                      payload_has_exact_uid_and_position_lanes=True,
                      host_page_size=128, native_page_order=host.page_allocations,
                      host_allocated_rows=c.req_to_host_pool_allocated_len.tolist(),
                      host_map_sha256=sha256(c.req_to_host_pool.cpu().numpy().tobytes()).hexdigest(),
                      host_payload_sha256=sha256(b''.join(
                          buf.view(torch.uint8).numpy().tobytes() for buf in (host.k_buffer[0], host.v_buffer[0]))).hexdigest(),
                      scope="single-rank synthetic VMM/Graph and native host allocator; not full-model or timing proof")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-through", choices=("true", "false", "both"), default="both")
    parser.add_argument("--empty-host-path", action="store_true",
                        help="compare reservation-only backup with legacy backup using real native paged allocation")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires exactly one visible SM80 CUDA device")
    modes = (False, True) if args.write_through == "both" else (args.write_through == "true",)
    results = []
    for through in modes:
        controls = (False, True) if args.empty_host_path else (False,)
        paired = [gate(through, empty_host=args.empty_host_path, skip_empty=skip) for skip in controls]
        if args.empty_host_path:
            for key in ("host_page_size", "native_page_order", "host_allocated_rows", "host_map_sha256", "host_payload_sha256"):
                assert paired[0][key] == paired[1][key], f"empty backup differs from legacy: {key}"
            for before, after in zip(paired[0]["reservations"], paired[1]["reservations"], strict=True):
                assert all(before[key] == after[key] for key in ("records", "allocated", "host_map_sha256"))
            used = [row for row in paired[1]["reservations"] if row["used"]]
            assert bool(used) != through
            if not through:
                assert any(row["native_calls"] == 0 for row in used), "missing in-page shortcut"
                assert any(row["native_calls"] > 0 for row in used), "missing native page growth"
        results.extend(paired)
    print(json.dumps(dict(gate="steady-writeback-correctness", full_model_tested=False, results=results), indent=2))


if __name__ == "__main__":
    main()
