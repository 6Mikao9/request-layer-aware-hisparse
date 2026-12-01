"""Opt-in MiniMax compact swap-plan metadata from completed native D dispatches."""

from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re

import numpy as np


ENV = "VLLM_HMA_SWAP_PLAN_AUDIT"
RECEIPT_GLOB = "swap-plan-rank-*-dispatch-*.json"
PINS = {
    "distributed/kv_transfer/kv_connector/v1/hisparse/worker.py": "ea0165566e0a8fb9a923364cfd5edf5685adf3861c19c51d77cfa41e79f3ed1f",
    "models/minimax_m3/common/sparse_attention.py": "187ea8d23cccc4f4425e30746ce87e8edfc4934a1192cf1713f459641028e47a",
    "models/minimax_m3/nvidia/model.py": "f8a3cdf42cad1db86030b5b2fa9478d412e11fe15e75f1800fa1d1ad57c69976",
    "v1/hisparse/runtime.py": "5ed03d3ee6155591bf58461b7f292cf8c2ead53f12444491f5949cedba5def7b",
}
RESOLVE_SOURCE_SHA256 = "9619bacc9787244ec72e7d145c7fbf8bb39e2b65b28e207667a0b7a849ee6a5b"


def install_payload_write_snapshot(cls):
    """Keep views until the synchronous after-dispatch audit; never copy or change KV.

    The connector clears handle metadata at finish_forward. The saved tensors
    remain valid until the next execute_model call; the audit must finish first.
    Installed only for the explicit profiled payload check, never a clean run.
    """
    original = cls._clear_forward_mirror_state
    if getattr(original, "_hisparse_payload_snapshot", False):
        return

    @wraps(original)
    def clear(self):
        for handle in self.cache_handles:
            if handle.num_actual_tokens and handle.req_id_per_token is not None:
                handle._hisparse_payload_last_write = (
                    handle.mirror_slot_mapping, handle.req_id_per_token, int(handle.num_actual_tokens)
                )
        return original(self)

    clear._hisparse_payload_snapshot = True
    cls._clear_forward_mirror_state = clear


@dataclass(frozen=True)
class LayerPlan:
    layer: int
    counts: object
    indices: object
    blocks: int
    attention_stride: int
    token_rows_per_block: int
    bytes_per_token_row: int
    hot_table: object = None
    hot_slots: int = 0
    runtime: object = None
    handle: object = None


def layer_plans(worker, get_cache, expected_layers=60):
    groups = worker.kv_cache_config.kv_cache_groups
    context = worker.compilation_config.static_forward_context
    plans = []
    count_storage = set()
    index_storage = set()
    for group in groups:
        # The source group uses the original layer names, rather than the
        # synthesized resident names; its handles own both native views.
        if group.role.value != "hisparse_source":
            continue
        for name in group.layer_names:
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if match is None:
                raise ValueError("unrecognized MiniMax sparse layer name")
            handle = get_cache(context, name)
            rt, resident = handle.runtime, handle.view
            shared = rt.index_group.shared_topk
            counts, indices = shared.swap_counts, shared.physical_topk_indices
            count_ptr = counts.untyped_storage().data_ptr()
            index_ptr = indices.untyped_storage().data_ptr()
            if (not count_ptr or not index_ptr or count_ptr == index_ptr
                    or count_ptr in count_storage | index_storage or index_ptr in count_storage | index_storage
                    or not rt.is_group_leader or rt.index_group.followers):
                raise ValueError("aliased MiniMax per-layer swap plan storage")
            count_storage.add(count_ptr)
            index_storage.add(index_ptr)
            hot = rt.hot
            if (resident is None or hot.cache.data_ptr() != resident.cache.data_ptr()
                    or hot.cache.shape != resident.cache.shape or hot.cache.stride() != resident.cache.stride()
                    or rt.logical_block_size != hot.block_size or hot.block_size != resident.block_size
                    or hot.attention_block_stride != resident.attention_block_stride
                    or rt.logical_block_size <= 1 or hot.attention_block_stride < rt.logical_block_size
                    or len(hot.cache.shape) != 3 or hot.cache.shape[1] != rt.logical_block_size
                    or hot.cache.shape[2]*hot.cache.element_size() != 512
                    or len(counts.shape) != 1 or len(indices.shape) != 2
                    or counts.shape[0] != indices.shape[0] or indices.shape[1] <= 0):
                raise ValueError("unexpected MiniMax block-sparse attention address geometry")
            plans.append(LayerPlan(
                int(match[1]), counts, indices, hot.cache.shape[0],
                hot.attention_block_stride, rt.logical_block_size, 512,
                getattr(rt, "hot_block_table", None), getattr(rt, "region_stride", 0),
                rt, handle,
            ))
    if len(plans) != expected_layers or {plan.layer for plan in plans} != set(range(expected_layers)):
        raise ValueError("expected the complete unique MiniMax sparse layer set")
    return sorted(plans,key=lambda plan:plan.layer)


def summarize_layer(plan, actual_batch):
    if not 1 <= actual_batch <= plan.counts.shape[0]:
        raise ValueError("swap plan batch exceeds scratch capacity")
    counts = plan.counts[:actual_batch].detach().cpu().numpy()
    indices = plan.indices[:actual_batch].detach().cpu().numpy()
    if counts.dtype != np.int32 or indices.dtype != np.int32:
        raise ValueError("unexpected compact swap plan integer dtype")
    nonnegative = indices >= 0
    valid_counts = np.count_nonzero(nonnegative,axis=1)
    in_range = (indices // plan.attention_stride < plan.blocks) & (indices % plan.attention_stride == 0)
    bad_counts = (counts < 0) | (counts > valid_counts)
    blocks = None if np.any(bad_counts) else int(counts.sum(dtype=np.int64))
    token_rows = blocks*plan.token_rows_per_block if blocks is not None else None
    result = dict(
        layer=plan.layer, selected_nonnegative=int(valid_counts.sum()),
        selected_valid_in_range=int(np.count_nonzero(nonnegative & in_range)),
        selected_out_of_range=int(np.count_nonzero(nonnegative & ~in_range)),
        unexpected_negative_indices=int(np.count_nonzero(indices < -1)),
        selected_per_request_min=int(valid_counts.min()), selected_per_request_max=int(valid_counts.max()),
        invalid_swap_count_rows=int(np.count_nonzero(bad_counts)),
        requested_swap_blocks=blocks, requested_swap_token_rows=token_rows,
        nominal_payload_bytes=token_rows*plan.bytes_per_token_row if token_rows is not None else None,
        requested_swap_blocks_per_request=counts.tolist(),
    )
    if plan.hot_table is not None:
        table = plan.hot_table[:actual_batch, :plan.hot_slots].detach().cpu().numpy()
        if table.shape != (actual_batch, plan.hot_slots):
            raise ValueError("logical-block hot lease is narrower than the LRU state")
        # Unused all-zero leases may belong to fully resident requests. Any
        # partially populated lease must still back all logical hot slots.
        active = np.any(table != 0, axis=1)
        live = table[active]
        result.update(hot_slots=plan.hot_slots, populated_hot_leases=int(active.sum()),
                      invalid_hot_lease_entries=int(np.count_nonzero((live <= 0) | (live >= plan.blocks))),
                      duplicate_hot_lease_rows=int(sum(len(set(row.tolist())) != len(row) for row in live)))
    return result


def sample_selected_hot_payload(plan, actual_batch):
    """Diagnostic only: compare real selected hot rows to their authoritative host rows.

    Four offsets per full block, masking the current incomplete write block.
    Byte counts, never raw contents, go into the receipt. This adds synchronization
    and transfers and must never be enabled for clean performance measurements.
    """
    import torch
    rt, handle = plan.runtime, plan.handle
    hot, host = rt.hot.cache, rt.host_cache
    width = hot.shape[-1]
    host_block_rows = host.shape[1] // width
    if host.ndim != 2 or host.shape[1] % width or plan.token_rows_per_block != 128:
        raise ValueError("unexpected diagnostic host page layout")
    mapping = rt.request_state_indices[:actual_batch].long()
    if bool((mapping < 0).any().item()):
        raise ValueError("active request lacks a persistent hot state row")
    keys = rt.index_group.device_global_indices.index_select(0, mapping).cpu().numpy()
    table = rt.hot_block_table[:actual_batch, :plan.hot_slots].cpu().numpy()
    selected = plan.indices[:actual_batch].cpu().numpy()
    rows = handle.mirror_slot_mapping
    owners = handle.req_id_per_token
    count = int(handle.num_actual_tokens)
    if not count or owners is None:
        rows, owners, count = getattr(handle, "_hisparse_payload_last_write", (None, None, 0))
    if rows is None or owners is None or count < actual_batch:
        raise ValueError("cannot establish valid token range of current decode blocks")
    writes = dict(zip(owners[:count].cpu().tolist(), rows[:count].cpu().tolist()))
    src_block, src_offset, dst_block, dst_offset = [], [], [], []
    missing_key = 0
    blocks = 0
    for request in range(actual_batch):
        if request not in writes or writes[request] < 0:
            raise ValueError("missing current host write row for sampled request")
        last = writes[request]
        slot_by_block = {int(b): s for s, b in enumerate(table[request]) if b > 0}
        for address in selected[request]:
            if address < 0:
                continue
            block, offset = divmod(int(address), plan.attention_stride)
            if block not in slot_by_block:
                continue                    # selected resident row, outside this hot-hit check
            key = int(keys[request, slot_by_block[block]])
            if key < 0:
                # Current write invalidation may already have removed a tail key.
                missing_key += 1
                continue
            blocks += 1
            for sample in (0, 31, 63, 127):
                if key // host_block_rows == last // host_block_rows and key + sample > last:
                    continue
                hb, hr = divmod(key + sample, host_block_rows)
                src_block.append(hb); src_offset.append(hr)
                dst_block.append(block); dst_offset.append(offset + sample)
    if not src_block:
        return dict(sampled_hot_blocks=blocks, sampled_token_rows=0,
                    invalidated_selected_hot_keys=missing_key, differing_bytes=0)
    gpu_blocks = torch.tensor(dst_block, dtype=torch.long, device=hot.device)
    gpu_offsets = torch.tensor(dst_offset, dtype=torch.long, device=hot.device)
    actual = hot[gpu_blocks, gpu_offsets].contiguous().cpu().view(torch.uint8)
    expected = host.view(host.shape[0], host_block_rows, width)[src_block, src_offset].contiguous().view(torch.uint8)
    different = actual != expected
    return dict(sampled_hot_blocks=blocks, sampled_token_rows=len(src_block),
                offsets=[0, 31, 63, 127], current_tail_masked=True,
                invalidated_selected_hot_keys=missing_key,
                compared_bytes=actual.numel(), differing_bytes=int(different.sum().item()),
                differing_rows=int(different.any(dim=1).sum().item()))


class SwapPlanAudit:
    def __init__(self, batch, directory, indexer_audit=None):
        self.batch, self.directory = batch, directory
        self.first_full = None
        self.plans = None
        self.selection_previous = {}
        self.indexer_audit = indexer_audit
        self.indexer_graph_sampled = False

    def after_dispatch(self, identity, buckets, worker, get_cache, *, rank, synchronize, vote):
        if identity is None:
            return
        dispatch, actual_batch, min_d, max_d = identity
        first_full = self.first_full is None and actual_batch == self.batch
        if first_full:
            self.first_full = dispatch
        selection_audit = os.environ.get("VLLM_HMA_SELECTION_AUDIT") == "1"
        if self.indexer_audit is not None:
            if (actual_batch != self.batch or min_d != max_d
                    or (min_d != 1 and (not buckets or self.indexer_graph_sampled))):
                return
        if not selection_audit and not first_full and dispatch not in (96,128):
            return
        receipt = dict(schema="minimax-compact-swap-plan-v1", timing_qualified=False, rank=rank,
                       dispatch=dispatch, actual_batch=actual_batch, min_d=min_d, max_d=max_d,
                       graph_buckets=buckets, first_actual_full_batch=first_full, layers=[],
                       error_type=None, resolve_source_sha256=RESOLVE_SOURCE_SHA256,
                       nominal_payload_scope="requested compact logical blocks, not measured PCIe bytes")
        try:
            synchronize()
            if self.plans is None:
                self.plans = layer_plans(worker,get_cache)
        except Exception as error:
            receipt["error_type"] = type(error).__name__
            receipt["error_message"] = str(error)
        if vote(receipt["error_type"] is None):
            try:
                private_arrays = {}
                for plan in self.plans:
                    row = summarize_layer(plan,actual_batch)
                    if os.environ.get("VLLM_HMA_HOT_PAYLOAD_AUDIT") == "1":
                        row["hot_payload_sample"] = sample_selected_hot_payload(plan, actual_batch)
                    if selection_audit:
                        from benchmarks.vllm_minimax_selection_audit import summarize
                        detail, arrays = summarize(plan, actual_batch, previous=self.selection_previous.get(plan.layer))
                        row['selection_prestate'] = detail
                        self.selection_previous[plan.layer] = arrays
                        private_arrays.update({f'layer-{plan.layer}-{key}':value for key,value in arrays.items()})
                    receipt["layers"].append(row)
                if private_arrays:
                    private = self.directory / 'private-selection-prestate'
                    private.mkdir(exist_ok=True)
                    np.savez_compressed(private / f'rank-{rank}-dispatch-{dispatch}.npz', **private_arrays)
                if self.indexer_audit is not None:
                    private = self.directory / "private-indexer-numeric"
                    private.mkdir(mode=0o700, exist_ok=True)
                    owners = private_arrays["layer-0-owners"][:actual_batch]
                    expected_lengths = private_arrays["layer-0-seq_lens"][owners]
                    expected_selected = {layer: private_arrays[f"layer-{layer}-logical"][:actual_batch]
                                         for layer in self.indexer_audit.layers}
                    receipt["indexer_numeric"] = self.indexer_audit.read_dispatch(
                        ordinal=min_d, rank=rank, buckets=buckets, actual_batch=actual_batch,
                        expected_lengths=expected_lengths,
                        expected_selected=expected_selected,
                        private_npz=private / f"rank-{rank}-dispatch-{dispatch}.npz")
                    self.indexer_graph_sampled = bool(buckets)
            except Exception as error:
                receipt["error_type"] = type(error).__name__
                receipt["error_message"] = str(error)
        elif receipt["error_type"] is None:
            receipt["error_type"] = "PeerGeometryCheckFailed"
        receipt["local_ok"] = receipt["error_type"] is None and all(
            not any(row[key] for key in (
                "invalid_swap_count_rows", "selected_out_of_range", "unexpected_negative_indices"))
            for row in receipt["layers"]
        )
        try:
            path = self.directory / f"swap-plan-rank-{rank}-dispatch-{dispatch}.json"
            with path.open("x") as output:
                json.dump(receipt,output)
        except OSError:
            receipt["local_ok"] = False
        # Complete the diagnostic collectively before any rank resumes native work.
        vote(receipt["local_ok"])


def from_environment(mode, wave, directory):
    enabled = os.environ.get(ENV,"0")
    if enabled == "0":
        return None
    if (enabled != "1" or mode != "profiled" or not wave
            or any((row.get("tp"),row.get("import_placement"),row.get("staged_admission"),row.get("native_dispatch"))
                   != (4,"auto",True,True) for row in wave)):
        raise ValueError("swap plan audit requires profiled MiniMax TP4 staged native auto dispatch")
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise ValueError("cannot verify the vLLM swap plan source")
    root = Path(spec.origin).parent
    if any(sha256((root/path).read_bytes()).hexdigest() != expected for path,expected in PINS.items()):
        raise ValueError("unexpected vLLM MiniMax swap plan source")
    if os.environ.get("VLLM_HMA_HOT_PAYLOAD_AUDIT") == "1":
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
        install_payload_write_snapshot(HiSparseConnectorWorker)
    from benchmarks.vllm_minimax_indexer_numeric_audit import ENV as numeric_env
    indexer_audit = None
    if os.environ.get("VLLM_HMA_SELECTION_AUDIT") == "1":
        from benchmarks.vllm_minimax_selection_audit import install
        install()
        if os.environ.get(numeric_env) == "1":
            from benchmarks.vllm_minimax_indexer_numeric_audit import install as install_indexer
            indexer_audit = install_indexer()
    elif os.environ.get(numeric_env) == "1":
        raise ValueError("numeric indexer audit requires the selection audit")
    return SwapPlanAudit(len(wave),directory,indexer_audit)
