"""Exercise the installed r29 V2 C4 slot kernel and SM80 record scatter/gather under graph replay."""

import json
import os

import torch

from benchmarks.vllm_dsv4_abi_ops import canonical_gather, c4_store_scratch, scatter_c4


def model_indices(position, group, ids):
    if group == 0:
        return ids[position // 64] * 64 + position % 64
    if position % 4 != 3:
        return -1
    record = position // 4
    span = 64 if group == 1 else 128
    block = ids[record // span]
    return block * span + record % span if block else -1


def run():
    from benchmarks.vllm_dsv4_abi import install

    os.environ["VLLM_DSV4_PD_ABI"] = "c4-v1"
    install()
    from vllm.v1.worker.gpu import block_table

    if not hasattr(
        block_table, "_v4_pd_abi_sha256"
    ) or torch.cuda.get_device_capability() != (8, 0):
        raise ValueError("requires fresh r29 SM80 process with verified C4 overlay")
    kernel = block_table._compute_slot_mappings_kernel
    if (
        "c4_slot_modes" not in kernel.arg_names
        or "c4_mode = tl.load(c4_slot_modes + group_id)" not in kernel.src
    ):
        raise ValueError(
            "Triton JIT loaded a different C4 slot-kernel signature or body"
        )
    device = torch.device("cuda")
    tables = block_table.BlockTables(
        [64, 64, 512], 1, 16, [14, 14, 14], device, [64, 64, 512]
    )
    ids = [7, 3, 9, 2, 6, 1, 8, 4, 5, 10, 11, 12, 13, 14]
    for group in tables.block_tables:
        group.gpu[0, : len(ids)] = torch.tensor(ids, device=device)
    tables.c4_slot_modes.copy_(torch.tensor([0, 1, 2], device=device))
    row = torch.tensor([0], device=device, dtype=torch.int32)
    offsets = torch.tensor([0, 8], device=device, dtype=torch.int32)
    positions = torch.arange(252, 260, device=device)
    target = torch.zeros(20, 64, 584, device=device, dtype=torch.uint8)
    template = torch.zeros(8, 1, 584, device=device, dtype=torch.uint8)
    template[:, :, 0:448] = 0x38
    template[:, :, 576:584] = 128
    template[:, :, 448:576] = torch.full(
        (8, 1, 64), 3.0, dtype=torch.bfloat16, device=device
    ).view(torch.uint8)
    selected = torch.zeros((1, 2), device=device, dtype=torch.int64)

    def step():
        slots = tables.compute_slot_mappings(row, offsets, positions, 8)
        scratch, mapped = c4_store_scratch(target, slots[1], 8)
        scratch.copy_(template)
        scatter_c4(scratch, slots[1], target)
        return slots, canonical_gather(target, selected, 64)

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        slots, values = step()
    for first in (252, 508, 260):
        pos = list(range(first, first + 8))
        expect = [[model_indices(p, g, ids) for p in pos] for g in range(3)]
        positions.copy_(torch.tensor(pos, device=device))
        selected.copy_(torch.tensor([[v for v in expect[1] if v >= 0]], device=device))
        graph.replay()
        if slots.cpu().tolist() != expect:
            raise ValueError("live V2 slot mapping differs from CPU oracle")
        if not (values[..., :448] == 2).all() or not (values[..., 448:] == 3).all():
            raise ValueError("graph scatter or independent FP8/rope output differs")
    return dict(
        slot_kernel=block_table._v4_pd_abi_sha256,
        graph_replays=3,
        payload=2.0,
        rope=3.0,
    )


if __name__ == "__main__":
    print(json.dumps(run()))
