"""Compare MiniMax grouped and per-layer D2H write-back on one SM80 GPU."""

import json
from types import SimpleNamespace

import torch

from runtime.elastic_kv import ElasticKV, FLUSHED, MHALayers, OFFLOADED, RESIDENT

LAYERS = 60
BATCH = 32
HOT = 8
HOST_ROWS = 128
DIM = 128


def offsets():
    return [(32, 96)[(i // 2) % 2] for i in range(LAYERS)]


def mask(amount):
    return frozenset((i * 7) % LAYERS for i in range(amount))


def states(amount):
    selected = mask(amount)
    remaining = [i for i in range(LAYERS) if i not in selected]
    flushed = set(remaining[::7])
    return [OFFLOADED if i in selected else FLUSHED if i in flushed else RESIDENT for i in range(LAYERS)]


def create_device_rows(device):
    return [[torch.full((1024, 1, DIM), -113, dtype=torch.bfloat16, device=device)
             for _ in range(LAYERS)] for _ in range(2)]


def create_kv(device, source, *, through, grouped, producer=None):
    cuda = device.type == "cuda"
    destination = [[torch.full((HOST_ROWS, 1, DIM), -99, dtype=torch.bfloat16, pin_memory=cuda)
                    for _ in range(LAYERS)] for _ in range(2)]
    host = SimpleNamespace(k_buffer=destination[0], v_buffer=destination[1], token_stride_size=DIM * 2)
    c = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(
            400, 400 + BATCH * 16, device=device, dtype=torch.long).reshape(BATCH, 16)),
        req_to_device_buffer=torch.arange(2, 2 + BATCH * (HOT + 1), device=device,
                                          dtype=torch.long).reshape(BATCH, HOT + 1),
        device_buffer_size=HOT,
        decode_backup_stream=torch.cuda.Stream(device=device) if cuda else None,
        decode_producer_stream=producer,
        _backup_done_event=torch.cuda.Event() if cuda else None,
        _has_pending_backup=False,
    )

    def wait_for_backup():
        if c._has_pending_backup:
            torch.cuda.current_stream(device).wait_event(c._backup_done_event)
            c._has_pending_backup = False

    c.wait_for_pending_backup = wait_for_backup
    rows = MHALayers(torch, *source, host, batched_writeback=grouped)
    # Pool indices and model layer IDs differ so pointer packing must use the pool index.
    layers = tuple(101 + 3 * i for i in range(LAYERS))
    return ElasticKV(rows, c, layers=layers, managed=layers, hot_offset=offsets(), offloaded=(),
                     torch=torch, device=device, through=through)


def positions():
    # Nonconsecutive request indices, mixed short and dedicated-tail hot locations.
    slots = [(i * 9) % BATCH for i in range(BATCH)]
    records = [2 if i % 3 == 0 else 12 + i % 3 for i in range(BATCH)]
    destinations = [5 + 3 * i for i in range(BATCH)][::-1]
    return slots, records, destinations


def expected_groups(written, through):
    keys = [None, *sorted(set(offsets()))]
    return {key: tuple(i for i, (mode, offset) in enumerate(zip(written, offsets()))
                       if (mode == OFFLOADED and key is None)
                       or (mode == RESIDENT and through and key == offset))
            for key in keys}


def source_rows(slots, records, offset):
    # Independent physical geometry, derived from the fixture definitions.
    if offset is None:
        return [2 + slot * (HOT + 1) + min(record, HOT) for slot, record in zip(slots, records)]
    return [400 + slot * 16 + record + offset for slot, record in zip(slots, records)]


def assert_bytes(actual, expected):
    if not torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise AssertionError("host bytes differ from independent expected rows")


def check_ptrs(kv, groups):
    rows = kv.rows
    source_parts = (rows.k, rows.host.k_buffer, rows.v, rows.host.v_buffer)
    for selected in groups.values():
        if not selected:
            continue
        pointers = rows._backup_ptrs[selected]
        assert len(pointers) == 4
        for part, pointer in zip(source_parts, pointers, strict=True):
            assert pointer.dtype == torch.uint64 and pointer.is_cuda and pointer.is_contiguous()
            assert tuple(pointer.shape) == (len(selected),)
            assert pointer.cpu().tolist() == [part[i].data_ptr() for i in selected]


def gate(through):
    device = torch.device("cuda:0")
    schedule = torch.cuda.current_stream(device)
    producer = torch.cuda.Stream(device=device)
    source = create_device_rows(device)
    candidate = create_kv(device, source, through=through, grouped=True, producer=producer)
    reference = create_kv(device, source, through=through, grouped=False, producer=producer)
    slots, records, destinations = positions()
    host = torch.tensor(destinations, dtype=torch.long, device=device)
    saved_pointers = {}
    receipts = []
    for iteration, amount in enumerate((32, 40, 32)):
        written = states(amount)
        groups = expected_groups(written, through)
        plan = {i: torch.tensor(source_rows(slots, records, offset), device=device)
                for offset, layers in groups.items() for i in layers}
        wanted = [[torch.full_like(part[i], -99) for i in range(LAYERS)] for part in
                  (candidate.rows.host.k_buffer, candidate.rows.host.v_buffer)]
        gpu_values = {}
        for i in plan:
            for part in range(2):
                values = ((torch.arange(BATCH * DIM).view(BATCH, 1, DIM) + i * 37 + iteration * 79) % 251
                          - 117).to(torch.bfloat16)
                if part:
                    values = -values + 2
                wanted[part][i][destinations] = values
                gpu_values[part, i] = values.to(device)
        for kv in (candidate, reference):
            kv.written = list(written)
            for part in (kv.rows.host.k_buffer, kv.rows.host.v_buffer):
                for tensor in part:
                    assert tensor.is_pinned()
                    tensor.fill_(-99)

        with torch.cuda.stream(producer):
            producer.wait_stream(schedule)
            # Keep the producer behind the caller. Missing producer->backup
            # ordering would copy stale/sentinel data in this test.
            torch.cuda._sleep(5_000_000)
            for i, rows in plan.items():
                for part in range(2):
                    source[part][i].index_copy_(0, rows, gpu_values[part, i])

        for kv in (candidate, reference):
            kv.write_through(slots, records, host)
            assert kv.c._has_pending_backup
            assert kv.hosted == {slot: record + 1 for slot, record in zip(slots, records)}
            kv.c.wait_for_pending_backup()
            assert not kv.c._has_pending_backup

        with torch.cuda.stream(producer):
            # Reuse the very same tail rows after the caller's backup-event waits.
            producer.wait_stream(schedule)
            for i, rows in plan.items():
                for part in range(2):
                    source[part][i].index_fill_(0, rows, -71)
        producer.synchronize()

        for part, (batch_buffers, native_buffers) in enumerate(zip(
                (candidate.rows.host.k_buffer, candidate.rows.host.v_buffer),
                (reference.rows.host.k_buffer, reference.rows.host.v_buffer), strict=True)):
            for i, (batched, native) in enumerate(zip(batch_buffers, native_buffers, strict=True)):
                assert_bytes(batched, native)
                assert_bytes(batched, wanted[part][i])
        for i, rows in plan.items():
            for part in range(2):
                assert torch.all(source[part][i][rows] == -71).item(), "test did not reuse device tail rows"
        check_ptrs(candidate, groups)
        for selected in (value for value in groups.values() if value):
            pointers = candidate.rows._backup_ptrs[selected]
            if selected in saved_pointers:
                assert pointers is saved_pointers[selected], "revisited mask rebuilt the pointer tables"
            saved_pointers[selected] = pointers
        receipts.append(dict(offloaded=amount, group_sizes=[len(value) for value in groups.values() if value],
                             resident_copied=sum(written[i] == RESIDENT for i in plan),
                             flushed_untouched=written.count(FLUSHED), layers_byte_checked=LAYERS))
    return dict(write_through=through, phases=receipts, pointer_tables_checked=len(saved_pointers),
                native_per_layer_reference=True, pinned_host=True, producer_backup_reuse_fenced=True)


def main():
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires one visible SM80 CUDA GPU")
    print(json.dumps(dict(gate="minimax-batched-writeback", model_serving=False,
                          results=[gate(False), gate(True)]), indent=2))


if __name__ == "__main__":
    main()
