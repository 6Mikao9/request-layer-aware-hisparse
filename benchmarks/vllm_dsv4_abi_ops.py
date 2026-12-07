"""C4 state-address, mirror and packed-record operations for the isolated r29 overlay."""

from copy import copy

import torch


def configure_slot_modes(config, tables, ctx):
    if tables.cp_size != 1 or torch.cuda.get_device_capability() != (8, 0):
        raise ValueError(
            "V4 Hybrid overlay requires SM80 and context parallel size one"
        )
    if any(
        getattr(ctx[n], "kv_cache_dtype", None) != "fp8_ds_mla"
        or type(ctx[n]).__name__ != "DeepseekV4FlashMLAAttention"
        for g in config.kv_cache_groups
        if g.role.value == "hisparse_source"
        for n in g.layer_names
    ):
        raise ValueError(
            "qualified C4 overlay targets the packed FP8 SM80 FlashMLA worker"
        )
    modes = []
    for i, g in enumerate(config.kv_cache_groups):
        spec = g.kv_cache_spec
        if type(spec).__name__ == "HiSparseResidentSpec":
            if any(
                ctx[n.removesuffix(".hisparse_resident")].compress_ratio != 4
                for n in g.layer_names
            ):
                raise ValueError("mixed compressed resident group")
            if tables.blocks_per_kv_block[i] != 1:
                raise ValueError("unsupported split C4 resident page")
            modes.append(1)
        elif g.role.value == "hisparse_source":
            if (
                any(ctx[n].compress_ratio != 4 for n in g.layer_names)
                or tables.kernel_block_sizes[i] % 4
            ):
                raise ValueError("wrong C4 host block geometry")
            modes.append(2)
        else:
            modes.append(0)
    if not {1, 2} <= set(modes):
        raise ValueError("missing C4 HMA resident/host groups")
    tables.c4_slot_modes.copy_(
        torch.tensor(modes, device=tables.device, dtype=torch.int32)
    )


def build_c4_mirrors(coordinator, requests):
    # Scheduler admission, reclaim and spill run in raw-token units. Only DMA
    # row starts and lengths here count closed C4 records.
    facade = copy(coordinator)
    facade.resident_managers = tuple(copy(m) for m in coordinator.resident_managers)
    for manager in facade.resident_managers:
        manager.block_size //= 4
    spans = ((rid, n // 4, (n + k) // 4 - n // 4) for rid, n, k in requests)
    return facade._build_native_c4_mirrors(spans)


def canonical_gather(cache, indices, block_size):
    block_size = cache.shape[1]
    if cache.dtype != torch.uint8 or cache.shape[-1] != 584:
        raise ValueError("requires the r29 C4 448/64/8 E4M3 record")
    rows = cache.view(cache.shape[0], block_size, 584)
    selected = indices.clamp_min(0).long()
    record = rows[selected // block_size, selected % block_size]
    values = record[..., :448].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(record[..., 576:583].float() - 127).repeat_interleave(64, -1)
    rope = record[..., 448:576].contiguous().view(torch.bfloat16)
    return torch.cat(((values * scales).to(torch.bfloat16), rope), dim=-1)


def c4_store_scratch(cache, slots, rows):
    if cache.dtype != torch.uint8 or cache.shape[-1] != 584 or len(slots) > rows:
        raise ValueError("unexpected C4 compressor output geometry")
    # A native one-state physical page stores payload followed by scales.
    # Reserve a full aligned stride for each scratch page.
    backing = torch.empty((rows, 640), dtype=torch.uint8, device=cache.device)
    scratch = backing[:, :584].unsqueeze(1)
    seq = torch.arange(len(slots), device=slots.device, dtype=slots.dtype)
    mapped = torch.full((rows,), -1, device=slots.device, dtype=slots.dtype)
    mapped[: len(slots)] = torch.where(slots >= 0, seq, -1)
    return scratch, mapped


def scatter_c4(scratch, slots, target):
    if target.device.type == "cuda":
        from benchmarks.vllm_dsv4_scatter import scatter

        scatter(scratch, slots, target)
    else:
        active = slots >= 0
        idx = slots[active].long()
        target[idx // target.shape[1], idx % target.shape[1]] = scratch[: len(slots)][
            active, 0
        ]
