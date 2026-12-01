"""Opt-in vLLM MiniMax teacher-forcing logits and dual-stage Top-K parity harness.

Enabled only when ``VLLM_MINIMAX_TEACHER_PARITY`` points to a run config JSON.
Never active on clean performance paths.

Captures:
1. Full pre-sampling vocabulary logits shard per TP rank via
   ``model.compute_logits_local`` + ``model.lm_head.shard_indices``.
2. ``index_selected`` logical block IDs directly from ``decode_topk`` passed to
   ``minimax_m3_sparse_attn_decode``.
3. ``attention_consumed`` logical block IDs independently reconstructed from the
   actual ``physical_topk_idx`` passed to ``minimax_m3_sparse_attn_decode`` via
   the live resident block table, hot block table, host index keys, and source
   block table (never reusing ``decode_topk``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np


ENV = "VLLM_MINIMAX_TEACHER_PARITY"
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def canonical_prefix_sha256(token_ids: list[int] | tuple[int, ...] | np.ndarray) -> str:
    """Canonical SHA-256 of the exact consumed token ID list."""
    ids = [int(t) for t in token_ids]
    payload = json.dumps(ids, separators=(",", ":")).encode("ascii")
    return sha256(payload).hexdigest()


def prompt_sha256(token_ids: list[int] | tuple[int, ...]) -> str:
    """Match ``benchmarks.vllm_hma_producer.ids_hash`` prompt identity."""
    return canonical_prefix_sha256(token_ids)


def resolve_attention_consumed(
    *,
    physical_topk: np.ndarray,
    owners: np.ndarray,
    seq_lens: np.ndarray,
    source_table: np.ndarray,
    resident_table: np.ndarray | None,
    hot_block_table: np.ndarray | None,
    state_indices: np.ndarray | None,
    device_global_indices: np.ndarray | None,
    attention_block_stride: int,
    num_blocks: int,
    logical_block_size: int = 128,
    null_block: int = 0,
    decode_topk_fallback: np.ndarray | None = None,
) -> tuple[list[list[list[int]]], dict[str, int]]:
    """Independently translate physical attention block offsets into logical block IDs.

    Returns ``(logical_by_head_req, counters)`` where ``logical_by_head_req`` has
    shape ``[num_kv_heads, actual_batch, topk_width]``.
    """
    actual_batch = int(len(owners))
    if physical_topk is None:
        if decode_topk_fallback is None:
            raise ValueError("missing both physical_topk and decode_topk_fallback")
        arr = np.asarray(decode_topk_fallback, dtype=np.int64)
        out = arr[:, :actual_batch, :].tolist()
        valid = int(np.count_nonzero(arr[:, :actual_batch, :] >= 0))
        return out, {
            "resident_consumed": valid,
            "hot_consumed": 0,
            "padding_consumed": int(arr[:, :actual_batch, :].size - valid),
        }

    if attention_block_stride <= 0 or num_blocks <= 0 or logical_block_size <= 0:
        raise ValueError("invalid physical attention geometry")
    if resident_table is None or hot_block_table is None or state_indices is None or device_global_indices is None:
        raise ValueError("missing live HiSparse inverse-mapping tables")

    phys = np.asarray(physical_topk, dtype=np.int64)
    num_kv_heads, cap_batch, width = phys.shape
    if cap_batch < actual_batch:
        raise ValueError("physical_topk batch smaller than actual_batch")

    # Build per-request inverse maps once.
    resident_invs: list[dict[int, int]] = []
    host_invs: list[dict[int, int]] = []
    hot_slots_by_block: list[dict[int, int]] = []
    owner_states: list[int] = []

    for r in range(actual_batch):
        owner = int(owners[r])
        if owner < 0:
            raise ValueError(f"negative owner req slot at row {r}: {owner}")
        seq_len = int(seq_lens[owner])
        visible_blocks = (seq_len + logical_block_size - 1) // logical_block_size
        if visible_blocks <= 0 or visible_blocks > source_table.shape[1] or visible_blocks > resident_table.shape[1]:
            raise ValueError(
                f"visible_blocks={visible_blocks} out of bounds for tables "
                f"(source={source_table.shape[1]}, resident={resident_table.shape[1]})"
            )
        state_idx = int(state_indices[owner])
        if state_idx < 0 or state_idx >= device_global_indices.shape[0]:
            raise ValueError(f"invalid request state index {state_idx} for owner {owner}")
        owner_states.append(state_idx)

        res_inv: dict[int, int] = {}
        for lb, b in enumerate(resident_table[owner, :visible_blocks]):
            bi = int(b)
            if bi != null_block and bi > 0:
                if bi in res_inv:
                    raise ValueError(f"aliased resident physical block {bi} in owner {owner}")
                res_inv[bi] = lb
        resident_invs.append(res_inv)

        host_inv: dict[int, int] = {}
        for lb, hb in enumerate(source_table[owner, :visible_blocks]):
            hbi = int(hb)
            if hbi > 0:
                if hbi in host_inv:
                    raise ValueError(f"aliased host block {hbi} in owner {owner}")
                host_inv[hbi] = lb
        host_invs.append(host_inv)

        hot_map: dict[int, int] = {}
        for slot, hb in enumerate(hot_block_table[owner]):
            hbi = int(hb)
            if hbi > 0:
                if hbi in hot_map:
                    raise ValueError(f"aliased hot block {hbi} in owner {owner}")
                if hbi in res_inv:
                    raise ValueError(f"block {hbi} present in both resident and hot tables for owner {owner}")
                hot_map[hbi] = slot
        hot_slots_by_block.append(hot_map)

    out: list[list[list[int]]] = []
    resident_consumed = 0
    hot_consumed = 0
    padding_consumed = 0

    for h in range(num_kv_heads):
        head_rows: list[list[int]] = []
        for r in range(actual_batch):
            res_inv = resident_invs[r]
            host_inv = host_invs[r]
            hot_map = hot_slots_by_block[r]
            state_idx = owner_states[r]
            keys = device_global_indices[state_idx]
            row_logical: list[int] = []
            for addr_raw in phys[h, r]:
                addr = int(addr_raw)
                if addr == -1:
                    row_logical.append(-1)
                    padding_consumed += 1
                    continue
                if addr < 0:
                    raise ValueError(f"unexpected negative physical address {addr} != -1")
                block, rem = divmod(addr, attention_block_stride)
                if rem != 0 or not (0 < block < num_blocks):
                    raise ValueError(
                        f"invalid attention physical address {addr}: "
                        f"block={block}, rem={rem}, stride={attention_block_stride}, num_blocks={num_blocks}"
                    )
                if block in res_inv:
                    row_logical.append(res_inv[block])
                    resident_consumed += 1
                elif block in hot_map:
                    slot = hot_map[block]
                    key = int(keys[slot])
                    if key < 0 or key % logical_block_size != 0:
                        raise ValueError(
                            f"unmapped or unaligned hot key {key} for physical block {block} slot {slot}"
                        )
                    host_block = key // logical_block_size
                    if host_block not in host_inv:
                        raise ValueError(
                            f"hot key host_block={host_block} absent from visible source_table"
                        )
                    row_logical.append(host_inv[host_block])
                    hot_consumed += 1
                else:
                    raise ValueError(
                        f"attention consumed unmapped physical block {block} (not resident or hot)"
                    )
            head_rows.append(row_logical)
        out.append(head_rows)

    return out, {
        "resident_consumed": resident_consumed,
        "hot_consumed": hot_consumed,
        "padding_consumed": padding_consumed,
    }


@dataclass
class ParityRuntimeState:
    config: dict[str, Any]
    out_dir: Path
    mode: str  # "record" or "force"
    tp: int
    vocab_size: int
    steps: int
    expected_layers: int = 60
    requests_by_sha: dict[str, dict[str, Any]] = field(default_factory=dict)
    forced_tokens: dict[str, list[int]] = field(default_factory=dict)
    plan_by_key: dict[tuple[str, str, int], tuple[str, int]] = field(default_factory=dict)
    active_layer_ctx: tuple[int, Any, Any, Any, int] | None = None
    snapshot_bank: dict[tuple[int, int, str], dict[str, Any]] = field(default_factory=dict)
    last_graph_bucket: int | None = None
    last_batch_input_ids: Any = None
    last_batch_qsl: Any = None
    last_batch_req_ids: list[str] | None = None
    rid_to_request_sha: dict[str, str] = field(default_factory=dict)
    seen_steps: dict[str, int] = field(default_factory=dict)
    recorded_tokens: dict[str, list[int]] = field(default_factory=dict)
    recorded_plan_rows: dict[tuple[str, str, int], dict[str, Any]] = field(default_factory=dict)
    rank_initialized: int | None = None
    summary_steps: list[dict[str, Any]] = field(default_factory=list)
    completed_written: bool = False

    @classmethod
    def from_env(cls) -> "ParityRuntimeState":
        cfg_path = Path(os.environ[ENV])
        cfg = json.loads(cfg_path.read_bytes())
        mode = cfg["mode"]
        if mode not in ("record", "force"):
            raise ValueError(f"unsupported teacher parity mode: {mode}")
        out_dir = Path(cfg["out"])
        out_dir.mkdir(parents=True, exist_ok=True)
        requests_by_sha = {entry["request"]: entry for entry in cfg["requests"]}
        forced = cfg.get("forced_tokens", {})
        if mode == "force":
            for req_sha in requests_by_sha:
                if req_sha not in forced or len(forced[req_sha]) != cfg["steps"]:
                    raise ValueError(f"missing or wrong-length forced_tokens for {req_sha}")
        plan_by_key: dict[tuple[str, str, int], tuple[str, int]] = {}
        if "plan_path" in cfg and cfg["plan_path"]:
            plan = json.loads(Path(cfg["plan_path"]).read_bytes())
            for row in plan["rows"]:
                plan_by_key[(row["sample"], row["request"], row["step"])] = (
                    row["prefix_sha256"],
                    row["visible_tokens"],
                )
        return cls(
            config=cfg,
            out_dir=out_dir,
            mode=mode,
            tp=int(cfg["tp"]),
            vocab_size=int(cfg["vocab_size"]),
            steps=int(cfg["steps"]),
            expected_layers=int(cfg.get("expected_layers", 60)),
            requests_by_sha=requests_by_sha,
            forced_tokens=forced,
            plan_by_key=plan_by_key,
        )


def _load_state() -> ParityRuntimeState | None:
    if not os.environ.get(ENV):
        return None
    global _GLOBAL_STATE
    if _GLOBAL_STATE is None:
        _GLOBAL_STATE = ParityRuntimeState.from_env()
    return _GLOBAL_STATE


_GLOBAL_STATE: ParityRuntimeState | None = None


def _copy_to_bank(torch, bank: dict[str, Any], name: str, src: Any) -> None:
    dst = bank.get(name)
    if dst is None:
        dst = bank[name] = torch.empty(src.shape, dtype=src.dtype, device=src.device)
    if dst.shape != src.shape or dst.dtype != src.dtype:
        raise ValueError(
            f"parity snapshot {name} shape/dtype changed: {tuple(dst.shape)}/{dst.dtype} "
            f"vs {tuple(src.shape)}/{src.dtype}"
        )
    dst.copy_(src)


def install_sparse_attention(module: Any) -> None:
    """Hook MiniMaxM3SparseTritonImpl.forward and minimax_m3_sparse_attn_decode."""
    state = _load_state()
    if state is None:
        return
    impl_cls = module.MiniMaxM3SparseTritonImpl
    orig_forward = impl_cls.forward
    orig_decode = module.minimax_m3_sparse_attn_decode
    if getattr(orig_forward, "_minimax_teacher_parity", False):
        return

    import torch

    @wraps(orig_forward)
    def wrapped_forward(self, layer, query, kv_cache, output, *, query_fp8=None):
        match = LAYER_RE.search(layer.layer_name)
        if match is None:
            return orig_forward(self, layer, query, kv_cache, output, query_fp8=query_fp8)
        layer_id = int(match[1])
        from vllm.forward_context import get_forward_context

        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return orig_forward(self, layer, query, kv_cache, output, query_fp8=query_fp8)
        main_md = attn_metadata[layer.layer_name]
        if main_md.num_decodes <= 0 or main_md.decode is None:
            return orig_forward(self, layer, query, kv_cache, output, query_fp8=query_fp8)
        d = main_md.decode
        nd = main_md.num_decode_tokens
        if d.decode_query_len != 1 or nd != main_md.num_decodes:
            return orig_forward(self, layer, query, kv_cache, output, query_fp8=query_fp8)
        prev = state.active_layer_ctx
        state.active_layer_ctx = (layer_id, layer, main_md, d, nd)
        try:
            return orig_forward(self, layer, query, kv_cache, output, query_fp8=query_fp8)
        finally:
            state.active_layer_ctx = prev

    @wraps(orig_decode)
    def wrapped_decode(
        q,
        kv_cache,
        topk_idx,
        block_table,
        seq_lens,
        num_kv_heads,
        sm_scale,
        output,
        decode_query_len,
        k_scale=None,
        v_scale=None,
        physical_topk_idx=None,
        physical_row_stride=0,
    ):
        ctx = state.active_layer_ctx
        if ctx is not None:
            layer_id, layer, main_md, d, nd = ctx
            mode = "graph" if torch.cuda.is_current_stream_capturing() else "eager"
            key = (layer_id, nd, mode)
            bank = state.snapshot_bank.setdefault(key, {})
            _copy_to_bank(torch, bank, "index_selected", topk_idx)
            _copy_to_bank(torch, bank, "owners", main_md.req_id_per_token[:nd])
            _copy_to_bank(torch, bank, "seq_lens", seq_lens)
            _copy_to_bank(torch, bank, "source_table", block_table)
            cache = getattr(layer, "hisparse_cache", None)
            if cache is not None:
                if physical_topk_idx is None:
                    raise ValueError(f"layer {layer_id} has hisparse_cache but physical_topk_idx is None")
                if cache.block_table is None:
                    raise ValueError(f"layer {layer_id} hisparse_cache.block_table is None")
                _copy_to_bank(torch, bank, "physical_topk", physical_topk_idx)
                _copy_to_bank(torch, bank, "resident_table", cache.block_table)
                _copy_to_bank(
                    torch,
                    bank,
                    "hot_block_table",
                    cache.runtime.hot_block_table[:, : cache.runtime.region_stride],
                )
                _copy_to_bank(torch, bank, "state_indices", cache.runtime.request_state_indices)
                _copy_to_bank(
                    torch,
                    bank,
                    "device_global_indices",
                    cache.runtime.index_group.device_global_indices,
                )
                bank["meta"] = {
                    "has_cache": True,
                    "attention_block_stride": int(physical_row_stride),
                    "num_blocks": int(cache.runtime.hot.cache.shape[0]),
                    "logical_block_size": int(cache.runtime.logical_block_size),
                    "num_kv_heads": int(num_kv_heads),
                }
            else:
                bank["meta"] = {
                    "has_cache": False,
                    "attention_block_stride": 0,
                    "num_blocks": 0,
                    "logical_block_size": 128,
                    "num_kv_heads": int(num_kv_heads),
                }
        return orig_decode(
            q,
            kv_cache,
            topk_idx,
            block_table,
            seq_lens,
            num_kv_heads,
            sm_scale,
            output,
            decode_query_len,
            k_scale=k_scale,
            v_scale=v_scale,
            physical_topk_idx=physical_topk_idx,
            physical_row_stride=physical_row_stride,
        )

    wrapped_forward._minimax_teacher_parity = True
    impl_cls.forward = wrapped_forward
    module.minimax_m3_sparse_attn_decode = wrapped_decode


def install_model_runner(module: Any) -> None:
    """Hook ModelCudaGraphManager.run_fullgraph and GPUModelRunner.{execute_model,sample}."""
    state = _load_state()
    if state is None:
        return

    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    runner_cls = module.GPUModelRunner
    if getattr(runner_cls.sample, "_minimax_teacher_parity", False):
        return

    orig_execute = runner_cls.execute_model
    orig_sample = runner_cls.sample
    orig_fullgraph = ModelCudaGraphManager.run_fullgraph

    import torch
    import torch.distributed as dist

    @wraps(orig_fullgraph)
    def wrapped_fullgraph(manager, desc, *args, **kwargs):
        state.last_graph_bucket = int(desc.num_tokens)
        return orig_fullgraph(manager, desc, *args, **kwargs)

    @wraps(orig_execute)
    def wrapped_execute(worker, scheduler_output, *args, **kwargs):
        dummy = args[1] if len(args) > 1 else kwargs.get("dummy_run", False)
        profile = args[3] if len(args) > 3 else kwargs.get("is_profile", False)
        if not dummy and not profile:
            state.last_graph_bucket = None
        return orig_execute(worker, scheduler_output, *args, **kwargs)

    @wraps(orig_sample)
    def wrapped_sample(worker, hidden_states, input_batch, grammar_output):
        rank = dist.get_rank()
        if state.rank_initialized is None:
            state.rank_initialized = rank
        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0 or input_batch.num_draft_tokens != 0:
            return orig_sample(worker, hidden_states, input_batch, grammar_output)

        # Identify tracked cohort requests by their sealed prompt SHA-256 on first sight.
        tracked_rows: list[tuple[int, str, dict[str, Any], int, int, list[int]]] = []
        torch.cuda.synchronize(worker.device)
        all_tokens_gpu = worker.req_states.all_token_ids.gpu
        for i, rid in enumerate(input_batch.req_ids):
            state_idx = int(input_batch.idx_mapping_np[i])
            seq_len = int(input_batch.num_computed_tokens_np[i]) + int(input_batch.num_scheduled_tokens[i])
            tokens_list = all_tokens_gpu[state_idx, :seq_len].cpu().tolist()
            if rid not in state.rid_to_request_sha:
                matched_sha = None
                for req_sha, entry in state.requests_by_sha.items():
                    plen = int(entry["prompt_len"])
                    if len(tokens_list) >= plen + 1 and prompt_sha256(tokens_list[:plen]) == req_sha:
                        if int(tokens_list[plen]) != int(entry["boundary_token"]):
                            raise ValueError(
                                f"boundary token mismatch for {req_sha}: "
                                f"got {tokens_list[plen]}, expected {entry['boundary_token']}"
                            )
                        matched_sha = req_sha
                        break
                if matched_sha is None:
                    continue
                state.rid_to_request_sha[rid] = matched_sha
            req_sha = state.rid_to_request_sha[rid]
            entry = state.requests_by_sha[req_sha]
            plen = int(entry["prompt_len"])
            step = seq_len - (plen + 1)
            if 0 <= step < state.steps:
                expected_step = state.seen_steps.get(req_sha, 0)
                if step != expected_step:
                    raise ValueError(
                        f"rank {rank} req {req_sha}: expected step {expected_step}, got {step}"
                    )
                tracked_rows.append((i, req_sha, entry, seq_len, step, tokens_list))

        if not tracked_rows:
            return orig_sample(worker, hidden_states, input_batch, grammar_output)
        if len(tracked_rows) != len(state.requests_by_sha) or num_reqs != len(state.requests_by_sha):
            raise ValueError(
                f"parity requires uniform full batch {len(state.requests_by_sha)}, "
                f"got tracked={len(tracked_rows)}, num_reqs={num_reqs}"
            )
        steps_set = {row[4] for row in tracked_rows}
        if len(steps_set) != 1:
            raise ValueError(f"non-uniform decode steps in batch: {steps_set}")
        step = steps_set.pop()

        # Verify consumed prefix against frozen plan (if force / plan_path provided).
        prefixes: dict[str, str] = {}
        for _, req_sha, entry, seq_len, _, tokens_list in tracked_rows:
            digest = canonical_prefix_sha256(tokens_list)
            prefixes[req_sha] = digest
            if state.mode == "force":
                # Verify against previously forced tokens if any.
                if step > 0:
                    plen = int(entry["prompt_len"])
                    expected_tail = state.forced_tokens[req_sha][:step]
                    if tokens_list[plen + 1 :] != expected_tail:
                        raise ValueError(
                            f"rank {rank} req {req_sha} step {step}: consumed tail diverged from forced tokens"
                        )
            key = (entry["sample"], req_sha, step)
            if key in state.plan_by_key:
                exp_digest, exp_vis = state.plan_by_key[key]
                if digest != exp_digest or seq_len != exp_vis:
                    raise ValueError(
                        f"rank {rank} {key}: consumed prefix/len mismatch "
                        f"(got len={seq_len} sha={digest[:12]}, expected len={exp_vis} sha={exp_digest[:12]})"
                    )

        # 1. Capture full-vocab local logits shard BEFORE original sample()!
        sample_hidden = hidden_states[input_batch.logits_indices]
        local_logits = worker.model.compute_logits_local(sample_hidden)
        shard = worker.model.lm_head.shard_indices
        vocab_start = int(shard.org_vocab_start_index)
        shard_len = int(shard.org_vocab_end_index - shard.org_vocab_start_index)
        if shard_len <= 0 or local_logits.shape[0] != num_reqs or local_logits.shape[1] < shard_len:
            raise ValueError(
                f"unexpected local_logits shape {tuple(local_logits.shape)} for shard_len={shard_len}"
            )
        logits_f32 = local_logits[:, :shard_len].float().cpu()
        if not bool(torch.isfinite(logits_f32).all().item()):
            raise ValueError(f"rank {rank} step {step}: nonfinite local logits")

        logits_path = state.out_dir / f"rank-{rank}-logits.jsonl"
        with logits_path.open("a", encoding="utf-8") as lf:
            for row_idx, req_sha, entry, _, _, _ in tracked_rows:
                row_obj = {
                    "sample": entry["sample"],
                    "request": req_sha,
                    "step": step,
                    "prefix_sha256": prefixes[req_sha],
                    "rank": rank,
                    "vocab_start": vocab_start,
                    "scores": logits_f32[row_idx].tolist(),
                }
                lf.write(json.dumps(row_obj, separators=(",", ":")) + "\n")

        # 2. Capture dual-stage Top-K (index_selected + independently mapped attention_consumed) across all 60 layers.
        cap_mode = "graph" if state.last_graph_bucket is not None else "eager"
        nd = state.last_graph_bucket if state.last_graph_bucket is not None else num_reqs
        missing = [lid for lid in range(state.expected_layers) if (lid, nd, cap_mode) not in state.snapshot_bank]
        if missing:
            raise ValueError(
                f"rank {rank} step {step}: missing snapshots for layers={missing[:5]} (nd={nd}, mode={cap_mode})"
            )

        topk_path = state.out_dir / f"rank-{rank}-topk.jsonl"
        step_resident = 0
        step_hot = 0
        layer_sigs_by_req: dict[str, set[str]] = {row[1]: set() for row in tracked_rows}

        with topk_path.open("a", encoding="utf-8") as tf:
            for layer_id in range(state.expected_layers):
                bank = state.snapshot_bank[(layer_id, nd, cap_mode)]
                meta = bank["meta"]
                idx_sel = bank["index_selected"][:, :num_reqs, :].detach().cpu().numpy().astype(np.int64)
                owners_np = bank["owners"][:num_reqs].detach().cpu().numpy()
                seq_lens_np = bank["seq_lens"].detach().cpu().numpy()
                source_np = bank["source_table"].detach().cpu().numpy()
                if meta["has_cache"]:
                    phys_np = bank["physical_topk"][:, :num_reqs, :].detach().cpu().numpy()
                    res_np = bank["resident_table"].detach().cpu().numpy()
                    hot_np = bank["hot_block_table"].detach().cpu().numpy()
                    state_np = bank["state_indices"].detach().cpu().numpy()
                    dgi_np = bank["device_global_indices"].detach().cpu().numpy()
                else:
                    phys_np = res_np = hot_np = state_np = dgi_np = None

                consumed, counters = resolve_attention_consumed(
                    physical_topk=phys_np,
                    owners=owners_np,
                    seq_lens=seq_lens_np,
                    source_table=source_np,
                    resident_table=res_np,
                    hot_block_table=hot_np,
                    state_indices=state_np,
                    device_global_indices=dgi_np,
                    attention_block_stride=meta["attention_block_stride"],
                    num_blocks=meta["num_blocks"],
                    logical_block_size=meta["logical_block_size"],
                    decode_topk_fallback=idx_sel,
                )
                step_resident += counters["resident_consumed"]
                step_hot += counters["hot_consumed"]

                if idx_sel.shape[0] != 1:
                    raise ValueError(f"expected 1 local kv head per rank, got {idx_sel.shape[0]}")

                for row_idx, req_sha, entry, seq_len, _, _ in tracked_rows:
                    sel_ids = [int(x) for x in idx_sel[0, row_idx].tolist()]
                    con_ids = [int(x) for x in consumed[0][row_idx]]
                    # Sanity: verify owner seq_len matches tracked seq_len
                    owner = int(owners_np[row_idx])
                    if int(seq_lens_np[owner]) != seq_len:
                        raise ValueError(
                            f"rank {rank} layer {layer_id} req {req_sha}: seq_len mismatch "
                            f"{seq_lens_np[owner]} != {seq_len}"
                        )
                    layer_sigs_by_req[req_sha].add(
                        sha256(json.dumps(sorted(x for x in con_ids if x >= 0)).encode()).hexdigest()
                    )
                    for stage_name, ids_out in (("index_selected", sel_ids), ("attention_consumed", con_ids)):
                        tf.write(
                            json.dumps(
                                {
                                    "sample": entry["sample"],
                                    "request": req_sha,
                                    "step": step,
                                    "prefix_sha256": prefixes[req_sha],
                                    "stage": stage_name,
                                    "layer": layer_id,
                                    "rank": rank,
                                    "local_head": 0,
                                    "global_head": rank,
                                    "logical_ids": ids_out,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        )

        state.summary_steps.append(
            {
                "step": step,
                "mode": cap_mode,
                "nd": nd,
                "resident_consumed": step_resident,
                "hot_consumed": step_hot,
                "min_distinct_layer_selections": min(len(v) for v in layer_sigs_by_req.values()),
                "max_distinct_layer_selections": max(len(v) for v in layer_sigs_by_req.values()),
            }
        )

        # 3. Call original sample(), record or overwrite sampled_token_ids.
        sampler_output, num_sampled, num_rejected = orig_sample(
            worker, hidden_states, input_batch, grammar_output
        )

        for row_idx, req_sha, entry, seq_len, _, tokens_list in tracked_rows:
            if state.mode == "record":
                tok = int(sampler_output.sampled_token_ids[row_idx, 0].item())
                state.recorded_tokens.setdefault(req_sha, []).append(tok)
                state.recorded_plan_rows[(entry["sample"], req_sha, step)] = {
                    "sample": entry["sample"],
                    "request": req_sha,
                    "step": step,
                    "prefix_sha256": prefixes[req_sha],
                    "visible_tokens": seq_len,
                }
            else:
                forced_tok = int(state.forced_tokens[req_sha][step])
                sampler_output.sampled_token_ids[row_idx, 0] = forced_tok
            state.seen_steps[req_sha] = step + 1

        if all(state.seen_steps.get(req_sha, 0) == state.steps for req_sha in state.requests_by_sha) and not state.completed_written:
            state.completed_written = True
            meta_out = {
                "rank": rank,
                "mode": state.mode,
                "steps": state.steps,
                "tp": state.tp,
                "vocab_size": state.vocab_size,
                "vocab_start": vocab_start,
                "shard_len": shard_len,
                "summary_steps": state.summary_steps,
            }
            if state.mode == "record":
                meta_out["recorded_tokens"] = state.recorded_tokens
                meta_out["plan_rows"] = [
                    state.recorded_plan_rows[k] for k in sorted(state.recorded_plan_rows)
                ]
            (state.out_dir / f"rank-{rank}-summary.json").write_text(
                json.dumps(meta_out, indent=2), encoding="utf-8"
            )

        return sampler_output, num_sampled, num_rejected

    wrapped_sample._minimax_teacher_parity = True
    ModelCudaGraphManager.run_fullgraph = wrapped_fullgraph
    runner_cls.execute_model = wrapped_execute
    runner_cls.sample = wrapped_sample


def build_plan_and_merge(
    arm_dir: Path,
    *,
    tp: int = 4,
    vocab_size: int = 200064,
    expected_layers: int = 60,
    write_plan: bool = False,
) -> dict[str, Any]:
    """Merge per-rank parity JSONLs and optionally emit frozen plan.json + forced_tokens.json."""
    summaries = []
    for r in range(tp):
        s_path = arm_dir / f"rank-{r}-summary.json"
        if not s_path.is_file():
            raise ValueError(f"missing {s_path}")
        summaries.append(json.loads(s_path.read_bytes()))

    # Verify contiguous vocab coverage across ranks.
    shards = sorted((s["vocab_start"], s["shard_len"], s["rank"]) for s in summaries)
    cursor = 0
    for start, length, r in shards:
        if start != cursor:
            raise ValueError(f"vocab shard gap/overlap at rank {r}: start={start} expected={cursor}")
        cursor += length
    if cursor != vocab_size:
        raise ValueError(f"merged vocab size {cursor} != {vocab_size}")

    merged_logits = arm_dir / "merged-logits.jsonl"
    merged_topk = arm_dir / "merged-topk.jsonl"
    with merged_logits.open("w", encoding="utf-8") as ml:
        for r in range(tp):
            with (arm_dir / f"rank-{r}-logits.jsonl").open(encoding="utf-8") as src:
                for line in src:
                    ml.write(line)
    with merged_topk.open("w", encoding="utf-8") as mt:
        for r in range(tp):
            with (arm_dir / f"rank-{r}-topk.jsonl").open(encoding="utf-8") as src:
                for line in src:
                    mt.write(line)

    info: dict[str, Any] = {
        "tp": tp,
        "vocab_size": vocab_size,
        "steps": summaries[0]["steps"],
        "merged_logits": str(merged_logits),
        "merged_topk": str(merged_topk),
        "resident_consumed_total": sum(
            row["resident_consumed"] for s in summaries for row in s["summary_steps"]
        ),
        "hot_consumed_total": sum(
            row["hot_consumed"] for s in summaries for row in s["summary_steps"]
        ),
        "min_distinct_layer_selections": min(
            row["min_distinct_layer_selections"] for s in summaries for row in s["summary_steps"]
        ),
        "graph_steps_per_rank": [
            sum(1 for row in s["summary_steps"] if row["mode"] == "graph") for s in summaries
        ],
        "eager_steps_per_rank": [
            sum(1 for row in s["summary_steps"] if row["mode"] == "eager") for s in summaries
        ],
    }

    if write_plan:
        if summaries[0]["mode"] != "record":
            raise ValueError("write_plan requires record mode summaries")
        # Verify all ranks agree on recorded_tokens and plan_rows.
        ref_tokens = summaries[0]["recorded_tokens"]
        ref_rows = summaries[0]["plan_rows"]
        for s in summaries[1:]:
            if s["recorded_tokens"] != ref_tokens or s["plan_rows"] != ref_rows:
                raise ValueError(f"rank {s['rank']} recorded tokens/plan differ from rank 0")
        layers_map = {
            str(layer): {str(r): [r] for r in range(tp)} for layer in range(expected_layers)
        }
        stage_spec = {
            "unit": "block",
            "block_size": 128,
            "width": 16,
            "padding_id": -1,
            "layers": layers_map,
        }
        plan = {
            "tp": tp,
            "vocab_size": vocab_size,
            "stages": {
                "index_selected": stage_spec,
                "attention_consumed": stage_spec,
            },
            "rows": ref_rows,
        }
        (arm_dir / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        (arm_dir / "forced_tokens.json").write_text(
            json.dumps(ref_tokens, indent=2), encoding="utf-8"
        )
        info["plan_path"] = str(arm_dir / "plan.json")
        info["forced_tokens_path"] = str(arm_dir / "forced_tokens.json")

    return info


def qualify_arms(
    plan_path: Path,
    ref_dir: Path,
    cand_dir: Path,
    *,
    tp: int = 4,
    vocab_size: int = 200064,
    expected_layers: int = 60,
) -> dict[str, Any]:
    """Merge (if needed) and run both tolerance and bitwise parity gates."""
    from contextlib import ExitStack
    from benchmarks.logit_parity_gate import Row
    from benchmarks.topk_parity_gate import qualify

    ref_info = build_plan_and_merge(
        ref_dir, tp=tp, vocab_size=vocab_size, expected_layers=expected_layers, write_plan=False
    )
    cand_info = build_plan_and_merge(
        cand_dir, tp=tp, vocab_size=vocab_size, expected_layers=expected_layers, write_plan=False
    )
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)

    def _run_gate(require_bitwise: bool) -> dict[str, Any]:
        with ExitStack() as stack:
            def read_json(p: Path):
                return map(json.loads, stack.enter_context(p.open(encoding="utf-8")))

            ref_topk = read_json(Path(ref_info["merged_topk"]))
            cand_topk = read_json(Path(cand_info["merged_topk"]))
            ref_logits = (Row(**r) for r in read_json(Path(ref_info["merged_logits"])))
            cand_logits = (Row(**r) for r in read_json(Path(cand_info["merged_logits"])))
            return qualify(
                ref_logits,
                cand_logits,
                ref_topk,
                cand_topk,
                plan=plan,
                require_bitwise=require_bitwise,
            )

    tolerance_res = _run_gate(require_bitwise=False)
    bitwise_res = _run_gate(require_bitwise=True)
    return {
        "schema": "vllm-minimax-teacher-parity-v1",
        "plan_sha256": sha256(plan_bytes).hexdigest(),
        "passes_teacher_parity": tolerance_res["passes_teacher_parity"],
        "passes_bitwise_parity": bitwise_res["passes_teacher_parity"],
        "reference_telemetry": {
            k: ref_info[k]
            for k in (
                "resident_consumed_total",
                "hot_consumed_total",
                "min_distinct_layer_selections",
                "graph_steps_per_rank",
                "eager_steps_per_rank",
            )
        },
        "candidate_telemetry": {
            k: cand_info[k]
            for k in (
                "resident_consumed_total",
                "hot_consumed_total",
                "min_distinct_layer_selections",
                "graph_steps_per_rank",
                "eager_steps_per_rank",
            )
        },
        "tolerance_gate": tolerance_res,
        "bitwise_logits": {
            "passes_logit_gate": bitwise_res["logits"]["passes_logit_gate"],
            "float32_bitwise_mismatch_rows": bitwise_res["logits"]["float32_bitwise_mismatch_rows"],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("arm_dir", type=Path)
    m.add_argument("--tp", type=int, default=4)
    m.add_argument("--vocab-size", type=int, default=200064)
    m.add_argument("--layers", type=int, default=60)
    m.add_argument("--write-plan", action="store_true")

    q = sub.add_parser("qualify")
    q.add_argument("plan", type=Path)
    q.add_argument("ref_dir", type=Path)
    q.add_argument("cand_dir", type=Path)
    q.add_argument("--tp", type=int, default=4)
    q.add_argument("--vocab-size", type=int, default=200064)
    q.add_argument("--layers", type=int, default=60)
    q.add_argument("--out", type=Path)

    args = parser.parse_args()
    if args.cmd == "merge":
        res = build_plan_and_merge(
            args.arm_dir,
            tp=args.tp,
            vocab_size=args.vocab_size,
            expected_layers=args.layers,
            write_plan=args.write_plan,
        )
        print(json.dumps(res, indent=2))
        return 0
    res = qualify_arms(
        args.plan,
        args.ref_dir,
        args.cand_dir,
        tp=args.tp,
        vocab_size=args.vocab_size,
        expected_layers=args.layers,
    )
    text = json.dumps(res, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if res["passes_teacher_parity"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
