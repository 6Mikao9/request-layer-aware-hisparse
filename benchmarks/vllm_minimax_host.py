"""Pinned r29 MiniMax GQA host-cache ownership. MLA keeps its native shared layout."""
import hashlib


RUNTIME = "vllm.v1.hisparse.runtime"
CORE = "vllm.v1.core.kv_cache_utils"
WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker"
CONNECTOR = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector"
PINS = {
    CORE: "36cc21acbf82211c51d520bafd20602b066d05bf22a509394d6f5953ded9e51f",
    RUNTIME: "5ed03d3ee6155591bf58461b7f292cf8c2ead53f12444491f5949cedba5def7b",
    WORKER: "ea0165566e0a8fb9a923364cfd5edf5685adf3861c19c51d77cfa41e79f3ed1f",
    CONNECTOR: "8bb2e0fe678e053505a84af01ed7c1fba0b18f0d5f9d8741424a094880f81e2a",
}


def groups(cfg, shared):
    model = cfg.model_config.hf_text_config
    if getattr(model, "architectures", None) != ["MiniMaxM3SparseForCausalLM"]:
        return None
    from benchmarks.vllm_hma_geometry import geometry
    geometry(model)
    tp = cfg.parallel_config.tensor_parallel_size
    if tp not in (1, 4, 8):
        raise ValueError("unsupported MiniMax host TP layout")
    return min(4, tp) if shared else tp


def pool_bytes(cfg, budget, shared):
    n = groups(cfg, shared)
    return budget if n is None else budget // n


def allocation(cfg):
    from vllm.distributed import get_tensor_model_parallel_rank
    n = groups(cfg, True)
    if n is None:
        return "", None
    tp = cfg.parallel_config.tensor_parallel_size
    rank = get_tensor_model_parallel_rank()
    width = tp // n
    head = rank // width
    return f"_kvhead{head}", (head * width, tuple(range(0, tp, width)))


def writer(region, rank):
    return region is None or rank == getattr(region, "_minimax_owner", (0,))[0]


def exchange(region, handles, group):
    owners = getattr(region, "_minimax_owner", None)
    if owners is None:
        return group.broadcast_object(handles, src=0)
    local, leaders = owners
    if len(leaders) == group.world_size:
        return handles
    # The r29 message-queue broadcaster supports only src=0. Exchange the
    # writers' IPC handles once on the already-created TP Gloo group.
    import torch.distributed as dist
    received = [None] * group.world_size
    dist.all_gather_object(received, handles, group=group.cpu_group)
    if any((value is not None) != (i in leaders) for i, value in enumerate(received)):
        raise ValueError("unexpected MiniMax host event ownership")
    return received[local]


def report(region, cfg):
    leader, leaders = region._minimax_owner
    size = region.total_size_bytes
    return dict(leader=leader, leaders=list(leaders), physical_pool_bytes=size,
                visible_bytes_per_rank=size, total_physical_bytes=size * len(leaders),
                configured_total_bytes=int(cfg.attention_config.hisparse_config.host_pool_gib * 2**30))



def receipt(region, cfg):
    import json
    import os
    from pathlib import Path
    from vllm.distributed import get_tensor_model_parallel_rank
    rank = get_tensor_model_parallel_rank()
    data = dict(report(region, cfg), rank=rank, mmap_path=region.mmap_path, mmap_creator=region._creator, is_writer=writer(region, rank))
    directory = os.environ.get("VLLM_HMA_SSD_D_OUT") or os.environ.get("VLLM_HMA_SSD_CAPTURE")
    if directory:
        path = Path(directory) / f"minimax-host-rank-{rank}.json"
        path.write_text(json.dumps(data))
    return data


def validate_receipts(directory, tp):
    import json
    if tp not in (4, 8):
        raise ValueError("expected MiniMax TP4 or TP8")
    width = tp // 4
    leaders = list(range(0, tp, width))
    records = [json.loads((directory / f"minimax-host-rank-{i}.json").read_bytes()) for i in range(tp)]
    paths = set()
    physical = budget = None
    for leader in leaders:
        replicas = records[leader:leader+width]
        first = replicas[0]
        for i, r in enumerate(replicas, leader):
            if (r["rank"] != i or r["leader"] != leader or r["leaders"] != leaders
                    or r["is_writer"] != (i == leader) or r["mmap_path"] != first["mmap_path"]
                    or r["physical_pool_bytes"] != r["visible_bytes_per_rank"]
                    or r["physical_pool_bytes"] <= 0
                    or r["total_physical_bytes"] != 4 * r["physical_pool_bytes"]
                    or r["total_physical_bytes"] > r["configured_total_bytes"]):
                raise ValueError("incorrect MiniMax shard ownership or budget")
            if physical is not None and (physical, budget) != (r["total_physical_bytes"], r["configured_total_bytes"]):
                raise ValueError("inconsistent physical budget")
            physical, budget = r["total_physical_bytes"], r["configured_total_bytes"]
        if sum(r["mmap_creator"] for r in replicas) != 1 or first["mmap_path"] in paths:
            raise ValueError("overlapping or stale MiniMax head mmap")
        paths.add(first["mmap_path"])
    return dict(tp=tp, writers=leaders, physical_head_pools=len(paths),
                per_head_bytes=physical//4, visible_bytes_per_rank=physical//4,
                total_physical_bytes=physical, configured_total_bytes=budget)


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("r29 host ownership anchor mismatch: " + old)
    return source.replace(old, new)


def fix_resident_null_block(source):
    # The pinned BlockPool reserves block 0 as the null placeholder. The final
    # resolver argument is a block ID, not source_block_size (128 for MiniMax).
    # Confusing them treats evicted pages as GPU block 0 and block 128 as absent.
    return replace(source,
                   "            else 0,\n            source_block_size,\n        )",
                   "            else 0,\n            resident_null_block=0,\n        )")


def fix_block_invalidation_and_stats(source):
    # With logical_block_size > 1 (128 for MiniMax), device_global_indices
    # stores block-aligned host row starts (physical_block * 128), while
    # mirror_slot_mapping carries per-token host slots (physical_block * 128 + offset).
    # Align written_slots to block starts so writes at offset != 0 invalidate
    # stale hot entries; also scale stats_row_bytes by logical_block_size so
    # reported H2D bytes match full-block gathers.
    source = replace(
        source,
        "        index_group.stats_row_bytes += row_bytes\n",
        "        index_group.stats_row_bytes += row_bytes * self.logical_block_size\n",
    )
    return replace(
        source,
        "        torch.ops._C_cache_ops.hisparse_invalidate_written_slots(\n"
        "            self.index_group.device_global_indices,\n"
        "            self.request_state_indices,\n"
        "            req_id_per_token[:num_tokens],\n"
        "            written_slots[:num_tokens],\n"
        "        )\n",
        "        slots = written_slots[:num_tokens]\n"
        "        if self.logical_block_size > 1:\n"
        "            slots = torch.where(\n"
        "                slots >= 0,\n"
        "                torch.div(slots, self.logical_block_size, rounding_mode=\"floor\")\n"
        "                * self.logical_block_size,\n"
        "                slots,\n"
        "            )\n"
        "        torch.ops._C_cache_ops.hisparse_invalidate_written_slots(\n"
        "            self.index_group.device_global_indices,\n"
        "            self.request_state_indices,\n"
        "            req_id_per_token[:num_tokens],\n"
        "            slots,\n"
        "        )\n",
    )


def fix_spill_transfer_durability(source):
    # The pinned MiniMax runtime gates host_mirror_required with
    # `not self.all_context_pages_resident`, so rows written while all pages
    # are GPU-resident are NOT mirrored to host DRAM. Skipping _enqueue_transfers
    # when eager_host_mirror=True falsely marks unmirrored pages as durable on
    # host before releasing GPU blocks, causing silent zero/stale host reads.
    return replace(
        source,
        "    def _submit_transfers(self, transfers: list[SparseKVPageTransfer]) -> None:\n"
        "        if self.cache_handles[0].runtime.eager_host_mirror:\n"
        "            self._record_transfer_completion(transfers)\n"
        "        else:\n"
        "            self._enqueue_transfers(transfers)\n",
        "    def _submit_transfers(self, transfers: list[SparseKVPageTransfer]) -> None:\n"
        "        self._enqueue_transfers(transfers)\n",
    )


def patch(name, raw):
    import os
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("unexpected r29 host pool source " + name)
    s = raw.decode()
    lifecycle = os.environ.get("VLLM_HMA_LIFETIME_RESET", "1")
    if lifecycle not in ("0", "1"):
        raise ValueError("unknown HMA lifecycle reset variant")
    if name == CONNECTOR:
        if lifecycle == "0":
            return s
        s = replace(s, "    all_context_pages_resident: bool\n",
                    "    all_context_pages_resident: bool\n"
                    "    state_reset_ids: tuple[str, ...] = ()\n"
                    "    state_finished_ids: tuple[str, ...] = ()\n")
        s = replace(s, "        return HiSparseConnectorMetadata(\n",
                    "        from benchmarks.vllm_hma_request_lifecycle import reset_ids\n"
                    "        return HiSparseConnectorMetadata(\n")
        return replace(s, "            self.coordinator.all_context_pages_resident(scheduled_requests),\n",
                       "            self.coordinator.all_context_pages_resident(scheduled_requests),\n"
                       "            state_reset_ids=reset_ids(scheduler_output),\n"
                       "            state_finished_ids=tuple(scheduler_output.finished_req_ids),\n")
    if name == CORE:
        return replace(s, "    return int(config.host_pool_gib * 2**30)",
                       "    from benchmarks.vllm_minimax_host import pool_bytes\n"
                       "    return pool_bytes(vllm_config, int(config.host_pool_gib * 2**30), "
                       "use_shared_hisparse_host_pool(vllm_config))")
    if name == RUNTIME:
        s = fix_resident_null_block(s)
        s = fix_block_invalidation_and_stats(s)
        gather = os.environ.get("VLLM_MINIMAX_PAGE_GATHER", "native")
        if gather == "row-parallel-v1":
            s = replace(s, "import torch\n", "import torch\nimport benchmarks.vllm_page_gather_op\n")
            s = replace(s, "        torch.ops._C_cache_ops.hisparse_gather_compact(\n",
                        "        torch.ops.hisparse_bench.page_gather(\n")
        elif gather != "native":
            raise ValueError("unknown frozen MiniMax gather variant: " + gather)
        s = replace(s, "    region = SharedOffloadRegion(",
                    "    from benchmarks.vllm_minimax_host import allocation\n"
                    "    suffix, owners = allocation(vllm_config)\n"
                    "    region = SharedOffloadRegion(")
        s = replace(s, 'f"dp{vllm_config.parallel_config.data_parallel_index}"',
                    'f"dp{vllm_config.parallel_config.data_parallel_index}{suffix}"')
        return replace(s, "    return pools, [], region",
                       "    if owners is not None:\n"
                       "        region._minimax_owner = owners\n"
                       "        from benchmarks.vllm_minimax_host import receipt\n"
                       "        logger.info('MiniMax host pool %s', receipt(region, vllm_config))\n"
                       "    return pools, [], region")
    if lifecycle == "1":
        s = replace(s, "            if metadata.row_mirrors:\n"
                       "                for runtime in self.leader_runtimes:\n"
                       "                    runtime.reset_request_state_indices(request_state_indices)\n",
                    "            # Lifecycle reset is handled below, including deferred PD admissions.\n")
        s = replace(s, "        if request_state_indices is not None:\n",
                    "        from benchmarks.vllm_hma_request_lifecycle import reset_new_owners\n"
                    "        reset_new_owners(self, metadata, request_state_indices, request_ids)\n"
                    "        if request_state_indices is not None:\n")
    s = fix_spill_transfer_durability(s)
    s = replace(s, "    return shared_host_region is None or get_tensor_model_parallel_rank() == 0",
                "    from benchmarks.vllm_minimax_host import writer\n"
                "    return writer(shared_host_region, get_tensor_model_parallel_rank())")
    s = replace(s, "ipc_handles = get_tp_group().broadcast_object(ipc_handles, src=0)",
                "from benchmarks.vllm_minimax_host import exchange\n"
                "    ipc_handles = exchange(shared_host_region, ipc_handles, get_tp_group())")
    return replace(s, "            if get_tensor_model_parallel_rank() == 0:",
                   "            if self.is_host_writer:")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Validate all MiniMax HMA host shard receipts")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tp", required=True, type=int, choices=(4, 8))
    args = parser.parse_args()
    print(json.dumps(validate_receipts(args.directory, args.tp)))
