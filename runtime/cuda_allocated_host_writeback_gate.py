"""Validate allocated-host writeback with native pinned-host D2H on one SM80."""

import json
from types import SimpleNamespace

from runtime.elastic_kv import ElasticKV, MHALayers


def run(torch, *, through):
    device = torch.device("cuda:0")
    page, dim, width, hot = 128, 128, 1024, 512
    k, v = [
        [((torch.arange(4096, device=device) + 19 * part - 3 * layer) % 113).to(
            torch.bfloat16).view(-1, 1, 1).expand(-1, 1, dim).contiguous() for layer in range(2)]
        for part in range(2)
    ]
    host_rows = 3 * width

    def create():
        host = SimpleNamespace(k_buffer=[], v_buffer=[], token_stride_size=dim * 2)
        for planes in (host.k_buffer, host.v_buffer):
            planes.extend(torch.full((host_rows, 1, dim), -99, dtype=torch.bfloat16,
                                     pin_memory=True) for _ in range(2))
        c = SimpleNamespace(
            mem_pool_device=SimpleNamespace(page_size=page), device_buffer_size=hot,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.arange(
                1, host_rows + 1, device=device).view(3, width)),
            req_to_device_buffer=torch.arange(
                1, 1 + 3 * (hot + 1), device=device).view(3, hot + 1),
            req_to_host_pool=torch.arange(host_rows - 1, -1, -1, device=device).view(3, width),
            req_to_host_pool_allocated_len=torch.tensor([128, 128, 768], dtype=torch.int64),
            decode_backup_stream=torch.cuda.Stream(device=device),
            decode_producer_stream=None, _backup_done_event=torch.cuda.Event(),
            _has_pending_backup=False,
        )

        def wait():
            if c._has_pending_backup:
                c._backup_done_event.wait(torch.cuda.current_stream(device))
                c._has_pending_backup = False

        c.wait_for_pending_backup = wait
        return ElasticKV(MHALayers(torch, k, v, host), c, layers=(4, 9), managed=(4, 9),
                         hot_offset=(0, 128), offloaded=(4,), torch=torch, device=device,
                         through=through)

    candidate, reference = create(), create()
    phases = []

    def phase(records, active, *, expect_fast, reused=False):
        slots = active[:len(records)]
        seqs = [record + 2 for record in records] + [5] * (len(active) - len(records))
        lengths = torch.tensor(seqs, device=device, dtype=torch.int64)
        indices = torch.tensor(active, device=device, dtype=torch.int64)
        fast = candidate.try_allocated_writeback(slots, records, active, seqs, lengths, indices)
        if fast != expect_fast:
            raise AssertionError("allocated host writeback selected the wrong path")
        for kv in ((reference,) if fast else (candidate, reference)):
            c = kv.c
            # Model the stock allocator's rounded side effect on a page boundary.
            # Immutable physical addresses for this small fixture are reserved above.
            for slot, record in zip(slots, records, strict=True):
                end = (record // page + 1) * page
                c.req_to_host_pool_allocated_len[slot] = max(
                    int(c.req_to_host_pool_allocated_len[slot]), end
                )
            destinations = torch.cat([c.req_to_host_pool[slot, row:row + 1]
                                      for slot, row in zip(slots, records, strict=True)])
            kv.write_through(slots, records, destinations)
        for kv in (candidate, reference):
            if not kv.c._has_pending_backup:
                raise AssertionError("writeback did not publish its completion event")
            kv.c.wait_for_pending_backup()
        torch.cuda.current_stream(device).synchronize()
        if candidate.hosted != reference.hosted:
            raise AssertionError("hosted watermark differs")
        if not torch.equal(candidate.c.req_to_host_pool_allocated_len,
                           reference.c.req_to_host_pool_allocated_len):
            raise AssertionError("host allocation watermark differs")
        for part, (a, b) in enumerate(zip(
            (candidate.rows.host.k_buffer, candidate.rows.host.v_buffer),
            (reference.rows.host.k_buffer, reference.rows.host.v_buffer), strict=True
        )):
            for layer, (actual, expected) in enumerate(zip(a, b, strict=True)):
                if not actual.is_pinned() or not torch.equal(actual.view(torch.uint8),
                                                             expected.view(torch.uint8)):
                    raise AssertionError("pinned host payload or guards differ")
                if layer == 0 or through:
                    source = [1 + slot * (hot + 1) + min(row, hot) if layer == 0
                              else 1 + slot * width + row + 128
                              for slot, row in zip(slots, records, strict=True)]
                    values = torch.tensor([(row + 19 * part - 3 * layer) % 113 for row in source])
                    destination = [host_rows - 1 - (slot * width + ((row - 5) % width
                                   if reused and slot == 0 else row))
                                   for slot, row in zip(slots, records, strict=True)]
                    if not bool((actual[destination, 0, 0] == values).all()):
                        raise AssertionError("expected host destinations did not receive payload")
        phases.append({"fast_path": fast, "request_rows": len(records),
                       "long_records_using_reserved_hot_slot": sum(row > hot for row in records)})

    phase([767, 31], [2, 0], expect_fast=True)
    phase([768, 32], [2, 0], expect_fast=False)
    phase([769], [2, 1], expect_fast=False)  # A first-step skip is represented by the missing record.
    for kv in (candidate, reference):
        kv.finished(0)
        kv.c.req_to_host_pool_allocated_len[0] = 0
        kv.c.req_to_host_pool[0].copy_(torch.roll(kv.c.req_to_host_pool[0], 5))
    phase([2], [0], expect_fast=False, reused=True)
    phase([3, 770], [0, 2], expect_fast=True, reused=True)
    return {"write_through": through, "phases": phases, "byte_exact": True}


def main():
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("gate requires exactly one visible A100-class SM80 device")
    print(json.dumps({"schema": "minimax-allocated-host-writeback-gate-v1",
                      "results": [run(torch, through=False), run(torch, through=True)]}, indent=2))


if __name__ == "__main__":
    main()
