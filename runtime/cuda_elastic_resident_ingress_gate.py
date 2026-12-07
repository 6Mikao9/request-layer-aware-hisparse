"""Synthetic single-SM80 byte gate for MiniMax PD resident-layer ingress."""

import argparse
import json
from types import SimpleNamespace

PAGE, TAIL, DIM = 128, 96, 128
LAYERS = (0, 1, 2)
RESIDENT = (0, 2)
OFFSETS = (128, 384, 640)
CAPACITY = 2048
GUARD = -247
QUOTAS = (2, 8, 16)


def row_maps(generation):
    def rows(pages):
        return [page * PAGE + offset for page, count in zip(pages, (PAGE, PAGE, TAIL))
                for offset in range(count)]

    src_pages, dst_pages = (((4, 1, 6), (7, 2, 5)), ((5, 2, 1), (5, 7, 3)))[generation]
    return rows(src_pages), rows(dst_pages)


def pattern(torch, generation, part, layer):
    positions = torch.arange(2 * PAGE + TAIL).view(-1, 1, 1)
    dims = torch.arange(DIM).view(1, 1, -1)
    values = ((positions * 19 + dims * 7) % 113 + 1 + 13 * layer + 57 * generation)
    values[:, :, 0] = positions[:, :, 0] % PAGE + 1
    values[:, :, 1] = positions[:, :, 0] // PAGE + 1 + 4 * layer + 16 * generation
    return (values if part == 0 else -values).to(torch.bfloat16)


def verify_bytes(torch, actual, expected, *, phase, quota, generation, part, layer):
    if not torch.equal(actual.cpu().view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError(f"{phase} byte mismatch at quota={quota}, generation={generation}, "
                             f"part={part}, layer={layer}")


def gate(quotas):
    import torch
    from runtime import elastic_kv as ekv

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("resident ingress byte gate requires exactly one visible SM80 device")
    device = torch.device("cuda:0")
    shape = (2, len(LAYERS), CAPACITY, 1, DIM)
    records = 2 * PAGE + TAIL
    host = torch.empty(shape, dtype=torch.bfloat16, pin_memory=True)
    cache = torch.empty(shape, dtype=torch.bfloat16, device=device)
    observed = torch.empty_like(cache)
    host_pool = SimpleNamespace(k_buffer=list(host[0]), v_buffer=list(host[1]))
    request_rows = torch.empty((1, records), dtype=torch.int32, device=device)
    coordinator = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=request_rows))
    rows = ekv.MHALayers(torch, cache[0], cache[1], host_pool)
    kv = ekv.ElasticKV(rows, coordinator, layers=LAYERS, managed=LAYERS, hot_offset=OFFSETS,
                       offloaded=(1,), torch=torch, device=device)

    producer = torch.cuda.current_stream(device)
    staging = torch.cuda.Stream(device=device)
    consumer = torch.cuda.Stream(device=device)
    cache.fill_(GUARD)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        observed.copy_(cache)
    consumer.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=consumer):
        observed.copy_(cache)

    for quota in quotas:
        cache.fill_(GUARD)
        expected = torch.full(shape, GUARD, dtype=torch.bfloat16)
        for generation in range(2):
            src, dst = (torch.tensor(values) for values in row_maps(generation))
            source_oracle = torch.full(shape, GUARD, dtype=torch.bfloat16)
            for part in range(2):
                for layer in LAYERS:
                    payload = pattern(torch, generation, part, layer)
                    source_oracle[part, layer, src] = payload
                    if layer in RESIDENT:
                        expected[part, layer, dst + OFFSETS[layer]] = payload
            host.copy_(source_oracle)
            request_rows[0].copy_(dst)
            req = object()
            kv.fill_request(0, records, src.to(device), stream=staging, req=req, block_quota=quota)
            if len(kv.fills) != 1 or kv.fills[0][1] is not req:
                raise AssertionError("the submitted slot must own exactly one fill event")
            done, _ = kv.fills[0]
            with torch.cuda.stream(consumer):
                consumer.wait_event(done)
                graph.replay()
            consumer.synchronize()
            if kv.ready() != 1 or kv.live != {0: records} or kv.hosted != {0: records}:
                raise AssertionError("resident fill did not complete for the current slot owner")
            for part in range(2):
                for layer in LAYERS:
                    verify_bytes(torch, observed[part, layer], expected[part, layer], phase="graph",
                                 quota=quota, generation=generation, part=part, layer=layer)
                    verify_bytes(torch, host[part, layer], source_oracle[part, layer], phase="source",
                                 quota=quota, generation=generation, part=part, layer=layer)
            kv.fills.pop(0)
            kv.finished(0)
    return dict(status="pass", scope="synthetic single-SM80 resident ingress, no model or TP",
                quotas=list(quotas), slot_generations_per_quota=2, layers=len(LAYERS),
                resident=list(RESIDENT), records=records, tail_rows=TAIL,
                host_pinned_payload_bytes=host.numel() * host.element_size(),
                device_cache_and_graph_output_bytes=2 * cache.numel() * cache.element_size())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quota", type=int, choices=QUOTAS, action="append",
                        help="repeat to select quotas; defaults to 2, 8 and 16")
    args = parser.parse_args(argv)
    print(json.dumps(gate(tuple(args.quota) if args.quota else QUOTAS), indent=2))


if __name__ == "__main__":
    main()
