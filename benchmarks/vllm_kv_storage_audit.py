"""Startup storage metadata receipt for pinned vLLM V2 cache layouts."""

from collections import defaultdict
import json


def _storage_summary(tensors):
    # Distinct tensor views can share a storage, and separately wrapped memory
    # (such as an mmap) can expose overlapping storage intervals.
    intervals = defaultdict(set)
    for tensor in tensors:
        if tensor is None:
            continue
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if size:
            pointer = storage.data_ptr()
            if not pointer:
                raise ValueError("nonempty KV storage has no backing address")
            intervals[str(tensor.device)].add((pointer, pointer + size))
    totals = {}
    for device, extents in sorted(intervals.items()):
        end = total = allocations = 0
        for start, stop in sorted(extents):
            if start >= end:
                allocations += 1
            total += max(0, stop - max(start, end))
            end = max(end, stop)
        totals[device] = {"bytes": total, "disjoint_extents": allocations}
    return totals


def _bytes_on(summary, device_type):
    return sum(item["bytes"] for device, item in summary.items()
               if device.split(":")[0] == device_type)


def collect(worker, rank):
    cfg = worker.kv_cache_config
    context = worker.compilation_config.static_forward_context
    registered = worker.kv_caches_dict
    roles = defaultdict(list)
    metadata = []
    scratch = []
    regions = {}
    groups = []
    for group_id, group in enumerate(cfg.kv_cache_groups):
        role = group.role.value
        spec = group.kv_cache_spec
        spec_name = type(spec).__name__
        per_layer = getattr(spec, "kv_cache_specs", None)
        groups.append({
            "group_id": group_id,
            "role": role,
            "spec": spec_name,
            "layer_names_count": len(group.layer_names),
            "block_size": spec.block_size,
            "page_bytes": sum(
                (spec if per_layer is None else per_layer[name]).page_size_bytes
                for name in group.layer_names
            ),
            "block_pool_id": group.block_pool_id,
            "hot_blocks_per_request": getattr(spec, "blocks_per_request", None),
        })
        if spec_name == "HiSparseHotSpec":
            # The actual hot backing is bound to each source handle below.
            continue
        if spec_name == "HiSparseResidentSpec":
            role = "hisparse_resident"
        for name in group.layer_names:
            if role != "hisparse_source":
                roles[role].append(registered[name])
                continue
            handle = context[name].hisparse_cache
            runtime = handle.runtime
            roles["hisparse_hot"].extend(
                (runtime.hot_backing, runtime.hot.cache, runtime.hot.attention_cache)
            )
            roles["hisparse_resident"].append(handle.view.cache)
            roles[role].extend((runtime.host_cache, runtime.registered_host_pool))
            region = runtime.shared_host_region
            if region is not None:
                owner = getattr(region, "_minimax_owner", (0,))[0]
                regions[id(region)] = {"owner": owner, "bytes": region.total_size_bytes}
            index_group = runtime.index_group
            topk = index_group.shared_topk
            scratch.append(handle.mirror_staging_cache)
            metadata.extend((
                runtime.hot_block_table, runtime.request_state_indices,
                handle.block_table, handle.source_block_table, handle.slot_mapping,
                handle.mirror_slot_mapping, handle.local_mirror_source_slots,
                handle.mirror_staging_slots, handle.req_id_per_token,
                index_group.device_global_indices,
                index_group.lru_init, index_group.lru_slots, index_group.swap_stats,
                index_group.swap_stats_host, topk.device_topk_rows,
                topk.physical_topk_indices, topk.swap_host_physical_rows,
                topk.swap_device_physical_rows, topk.swap_counts, topk.valid_topk_counts,
            ))
    hybrid = bool(cfg.hisparse_host_num_blocks)
    if hybrid and (not roles["hisparse_hot"] or not roles["hisparse_source"]):
        raise ValueError("expected initialized HiSparse HMA source and hot views")
    all_kv = _storage_summary(
        tensor for collection in (registered.values(), worker.kv_caches, *roles.values())
        for tensor in collection
    )
    gpu_bytes = _bytes_on(all_kv, "cuda")
    gpu_strides = sorted({spec.block_stride for spec in cfg.kv_cache_tensors
                          if not spec.host_resident})
    if hybrid and len(gpu_strides) != 1:
        raise ValueError("expected one interleaved HiSparse GPU block stride")
    stride = gpu_strides[0] if hybrid else None
    configured_bytes = cfg.num_blocks * stride if stride is not None else None
    # A role's backing extent can be the whole shared slab. These figures
    # deliberately overlap and must not be summed.
    return {
        "rank": rank,
        "gpu_kv_storage_bytes": gpu_bytes,
        "gpu_role_backing_bytes": {
            role: _bytes_on(_storage_summary(tensors), "cuda")
            for role, tensors in sorted(roles.items()) if role != "hisparse_source"
        },
        "gpu_num_blocks": cfg.num_blocks,
        "gpu_block_stride": stride,
        "gpu_configured_bytes": configured_bytes,
        "gpu_storage_minus_configured_bytes": (
            gpu_bytes - configured_bytes if configured_bytes is not None else None
        ),
        "cache_groups": groups,
        "host_storage_visible_bytes": _bytes_on(all_kv, "cpu"),
        "host_shared_regions": sorted(regions.values(), key=lambda region: region["owner"]),
        "host_num_blocks": cfg.hisparse_host_num_blocks,
        "host_block_stride": cfg.hisparse_host_block_stride,
        "hisparse_kv_staging_storage_bytes": _storage_summary(scratch),
        "hisparse_metadata_storage_bytes": _storage_summary(metadata),
    }


def write_receipt(worker, rank, directory):
    data = collect(worker, rank)
    with (directory / f"kv-storage-rank-{rank}.json").open("x") as output:
        json.dump(data, output, sort_keys=True)
