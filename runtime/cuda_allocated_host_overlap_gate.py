"""Stress MiniMax backup ordering with a real producer CUDA Graph and shared tails."""

import json
from types import SimpleNamespace

from runtime.elastic_kv import ElasticKV, MHALayers


STEPS = 256
PAGE = 128
HOT = 512
WIDTH = 1024
DIM = 128
LAYERS = (0, 1)
SLOTS = (2, 0)
STARTS = (767, 701)
SENTINEL = -512


def _host_location(slot, record):
    return 3 * WIDTH - 1 - slot * WIDTH - record


def _watermark(position):
    return -(-position // PAGE) * PAGE


def _oracle(torch):
    result = torch.full((2, len(LAYERS), 3 * WIDTH, 1, DIM), SENTINEL, dtype=torch.bfloat16)
    for ordinal in range(STEPS):
        for token, (slot, start) in enumerate(zip(SLOTS, STARTS, strict=True)):
            host = _host_location(slot, start + ordinal)
            for part in range(2):
                for layer in LAYERS:
                    result[part, layer, host, 0] = torch.tensor([
                        (ordinal + 17 * token + 23 * part + 31 * layer + 3 * col) % 251
                        for col in range(DIM)
                    ], dtype=result.dtype)
    return result


def run(torch, *, enabled, grouped, preallocated):
    device = torch.device("cuda:0")
    schedule = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device=device)
    backup = torch.cuda.Stream(device=device)
    src = [[torch.full((3 * (HOT + 1) + 1, 1, DIM), SENTINEL, device=device,
                       dtype=torch.bfloat16) for _ in LAYERS] for _ in range(2)]
    dst = [[torch.full((3 * WIDTH, 1, DIM), SENTINEL, pin_memory=True, dtype=torch.bfloat16)
            for _ in LAYERS] for _ in range(2)]
    host = SimpleNamespace(k_buffer=dst[0], v_buffer=dst[1], token_stride_size=2 * DIM)
    cpu_slots = list(SLOTS)
    allocated = torch.zeros(3, dtype=torch.int64)
    tables = torch.full((3, WIDTH), -1, device=device, dtype=torch.int64)
    host_rows = torch.arange(3 * WIDTH - 1, -1, -1, device=device).view(3, WIDTH)
    hot_rows = torch.arange(1, 3 * (HOT + 1) + 1, device=device).view(3, HOT + 1)
    c = SimpleNamespace(
        mem_pool_device=SimpleNamespace(page_size=PAGE), device_buffer_size=HOT,
        req_to_token_pool=SimpleNamespace(req_to_token=tables),
        req_to_device_buffer=hot_rows, req_to_host_pool=tables,
        req_to_host_pool_allocated_len=allocated, decode_producer_stream=producer,
        decode_backup_stream=backup, _backup_done_event=torch.cuda.Event(),
        _has_pending_backup=False,
    )

    def wait_for_backup():
        if c._has_pending_backup:
            c._backup_done_event.wait(torch.cuda.current_stream(device))
            c._has_pending_backup = False

    c.wait_for_pending_backup = wait_for_backup
    kv = ElasticKV(MHALayers(torch, *src, host, batched_writeback=grouped), c,
                   layers=LAYERS, managed=LAYERS, hot_offset=[0] * len(LAYERS),
                   offloaded=LAYERS, torch=torch, device=device, through=False)

    def publish_pages(slot, record_end):
        old = int(allocated[slot])
        new = _watermark(record_end)
        if new > old:
            tables[slot, old:new].copy_(host_rows[slot, old:new])
            allocated[slot] = new

    for slot, start in zip(SLOTS, STARTS, strict=True):
        publish_pages(slot, start + (STEPS if preallocated else 0))
    tail = hot_rows[list(SLOTS), HOT].contiguous()
    ordinal_values = torch.arange(STEPS, device=device, dtype=torch.int64)
    input_ordinal = torch.zeros((), device=device, dtype=torch.int64)
    base = (torch.arange(2, device=device)[None, None, :, None, None] * 17
            + torch.arange(2, device=device)[:, None, None, None, None] * 23
            + torch.arange(len(LAYERS), device=device)[None, :, None, None, None] * 31
            + torch.arange(DIM, device=device)[None, None, None, None, :] * 3)

    def produce():
        values = ((base + input_ordinal) % 251).to(torch.bfloat16)
        for part, planes in enumerate(src):
            for layer, plane in enumerate(planes):
                plane.index_copy_(0, tail, values[part, layer])

    producer.wait_stream(schedule)
    with torch.cuda.stream(producer):
        produce()
    schedule.wait_stream(producer)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=producer):
        produce()
    if grouped:
        # Warm the immutable layer pointer tables by copying one sentinel row.
        # Neither endpoint is used by a real request in this gate.
        backup.wait_stream(schedule)
        with torch.cuda.stream(backup):
            zero = torch.zeros(1, device=device, dtype=torch.int64)
            kv.rows.d2h_many(LAYERS, zero, torch.tensor([0], device=device))
        schedule.wait_stream(backup)

    # CUDA schedule inputs use fresh allocations from retained pinned views.
    # The legacy path still executes its own original Python-list staging.
    cpu_lengths = torch.tensor([[start + ordinal + 2 for start in STARTS]
                                for ordinal in range(STEPS)], pin_memory=True, dtype=torch.int64)
    cpu_slot_rows = torch.tensor([SLOTS] * STEPS, pin_memory=True, dtype=torch.int64)
    fast_count = 0
    fallback_count = 0

    for ordinal in range(STEPS):
        with torch.cuda.stream(producer):
            c.wait_for_pending_backup()  # Same dependency required before the next ModelRunner replay.
            input_ordinal.copy_(ordinal_values[ordinal], non_blocking=True)
            graph.replay()               # Every replay overwrites the very same two reserved tails.
        seqs = [start + ordinal + 2 for start in STARTS]
        records = [seq - 2 for seq in seqs]
        seq_lens = cpu_lengths[ordinal].to(device, non_blocking=True)
        slots = cpu_slot_rows[ordinal].to(device, non_blocking=True)
        used = enabled and kv.try_allocated_writeback(cpu_slots, records, cpu_slots, seqs, seq_lens, slots)
        if used:
            fast_count += 1
        else:
            fallback_count += 1
            for slot, record in zip(SLOTS, records, strict=True):
                publish_pages(slot, record + 1)
            destinations = torch.cat([tables[slot, record:record + 1]
                                      for slot, record in zip(SLOTS, records, strict=True)])
            kv.write_through(cpu_slots, records, destinations)

    torch.cuda.synchronize()
    result = torch.stack([torch.stack(planes) for planes in dst])
    expected = _oracle(torch)
    if not torch.equal(result.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError("asynchronous backup differs from the independent payload/guard oracle")
    if kv.hosted != {slot: start + STEPS for slot, start in zip(SLOTS, STARTS, strict=True)}:
        raise AssertionError("hosted watermark differs after asynchronous replay")
    expected_fallbacks = 0 if preallocated else sum(
        any((start + ordinal) % PAGE == 0 for start in STARTS) for ordinal in range(STEPS)
    )
    if (fast_count, fallback_count) != ((STEPS - expected_fallbacks, expected_fallbacks)
                                       if enabled else (0, STEPS)):
        raise AssertionError("the gate did not cover the expected allocated and growth paths")
    return {"allocated_host_writeback": enabled, "batched_writeback": grouped, "graph_steps": STEPS,
            "host_preallocated": preallocated,
            "fast_steps": fast_count, "fallback_steps": fallback_count,
            "byte_exact_including_guards": True, "same_reserved_tail_overwritten_each_step": True,
            "fallback_staging": "unmodified legacy list-to-device staging may block"}


def main():
    import argparse
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-batched", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires exactly one visible A100-class SM80 device")
    variants = (False, True) if args.include_batched else (False,)
    results = [run(torch, enabled=enabled, grouped=grouped, preallocated=preallocated)
               for grouped in variants for preallocated in (False, True)
               for enabled in (False, True)]
    print(json.dumps({"schema": "minimax-allocated-host-overlap-gate-v1",
                      "model_serving": False, "timing_qualified": False, "results": results}, indent=2))


if __name__ == "__main__":
    main()
