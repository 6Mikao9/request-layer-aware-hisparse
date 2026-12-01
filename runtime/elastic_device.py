"""SGLang integration of elastic per-layer HiSparse (issue #13): explicit, process-local, opt-in.

``install(config, digest)`` runs in a fresh worker before the KV pools exist and patches the pinned SGLang
e7399a46 symbols in ``SYMBOLS``. The HiSparse device pool's per-layer buffers become CUDA-VMM reservations with a
hot region (the stock device rows) and a resident region (one row per logical location); a physical chunk pool of
the bytes stock would have allocated backs whichever regions the current offload level needs. Logical capacity is
an allocator ceiling that grows as layers leave the GPU and shrinks (after compaction) when they return.

* resident layer: stores and reads go to its logical rows, like the stock non-HiSparse path; no swap-in (DSA and
  C4 page tables come from one kernel of ``elastic_route``).
* offloaded layer: the stock HiSparse path over its hot rows.
* steady mode: one decode CUDA Graph set per level (captured at start-up or on first use); a transition runs
  between batches, stops decode, copies, and selects another set.
* smooth mode: one graph set; every managed layer selects through its row of a device route table (the CUDA route
  kernels of ``elastic_route``, or their torch statements) around the stock swap-in, so a transition only
  rewrites the table; backfill copies are paced across steps and offloaded layers keep hitting stale rows.

Every managed layer writes its decode tokens through to host whichever mode wrote them, so offloading moves no
bytes to host. The controller (``elastic_policy``) runs on TP rank 0 every ``interval_steps`` decode batches and
its decision is broadcast on the coordinator's Gloo group, so all ranks change level at the same batch boundary.
Models: MiniMax-M3 (sparse MHA layers), the DSA family (GLM-5 / 5.1 / 5.2, DeepSeek-V3.2, with shared-index
groups) and the C4 layers of DeepSeek-V4-Flash (a row is one C4 page of 64 records; logical capacity counts full
tokens, hot rows count records).
"""
from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import json
import os
from pathlib import Path
import time

from . import elastic_config as ec
from . import elastic_kv as ekv
from . import elastic_memory as em
from . import elastic_policy as ep
from . import minimax_index_vmm as mi
from .dynamic_offload_device import PROVENANCE, _find, _patch, _restore, emit, pinned_digests

REPO_ROOT = Path(__file__).resolve().parents[1]

COORDINATOR = "srt/managers/hisparse_coordinator.py"
MEMORY_POOL = "srt/mem_cache/memory_pool.py"
HISPARSE_POOL = "srt/mem_cache/hisparse_memory_pool.py"
ALLOCATOR = "srt/mem_cache/allocator/hisparse.py"
SCHEDULER = "srt/managers/scheduler.py"
DISAGG = "srt/disaggregation/decode.py"
DECODE_GRAPH = "srt/model_executor/runner/decode_cuda_graph_runner.py"
FULL_GRAPH = "srt/model_executor/runner_backend/full_cuda_graph_backend.py"
MINIMAX_BACKEND = "srt/layers/attention/minimax_sparse_backend.py"
MINIMAX_OPS = "srt/layers/attention/minimax_sparse_ops/minimax_sparse.py"
DSA_BACKEND = "srt/layers/attention/dsa_backend.py"
DSV4_POOL = "srt/mem_cache/deepseek_v4_memory_pool.py"
DSV4_INDEXER = "srt/layers/attention/dsv4/indexer.py"
DSV4_COMPRESSOR = "srt/layers/attention/dsv4/compressor_v2.py"
INTERNAL_STATE = "srt/managers/scheduler_components/internal_state.py"
LEVEL_KEY = "hisparse_elastic_level"
PREFILL = "minimax_sparse_prefill"
_COORD = ("__init__", "_eager_backup_previous_token", "admit_request_into_staging", "admit_request_direct",
          "_preload_to_device_buffer", "alloc_device_buffer", "request_finished", "map_last_loc_to_buffer")
SYMBOLS = {
    "*": (
        *((COORDINATOR, f"HiSparseCoordinator.{name}", None) for name in _COORD),
        (COORDINATOR, "HiSparseCoordinator.swap_in_selected_pages", ("self", "req_pool_indices",
                                                                      "compressed_seq_lens", "top_k_result",
                                                                      "layer_id")),
        (COORDINATOR, "HiSparseCoordinator._run_swap_in_kernel", ("self", "req_pool_indices",
                                                                   "compressed_seq_lens", "top_k_result",
                                                                   "layer_id", "record_plan")),
        (COORDINATOR, "HiSparseCoordinator._run_copy_only_kernel", ("self", "num_reqs", "skip_layer")),
        (ALLOCATOR, "HiSparseTokenToKVPoolAllocator.__init__", ("self", "size", "page_size", "dtype", "device",
                                                                "kvcache", "need_sort", "host_to_device_ratio")),
        ("srt/mem_cache/allocator/paged.py", "PagedTokenToKVPoolAllocator.clear", ("self",)),
        (SCHEDULER, "Scheduler.get_next_batch_to_run", ("self", "running_batch", "last_batch")),
        (DISAGG, "SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run",
         ("self", "running_batch")),
        (DECODE_GRAPH, "DecodeCudaGraphRunner.capture", ("self",)),
        (FULL_GRAPH, "FullCudaGraphBackend.capture_one", ("self", "shape_key", "forward_fn")),
        (FULL_GRAPH, "FullCudaGraphBackend.can_run", ("self", "forward_batch", "shape_key")),
        (FULL_GRAPH, "FullCudaGraphBackend.replay", ("self", "shape_key", "static_forward_batch")),
        (INTERNAL_STATE, "SchedulerInternalStateController._update_handlers", ("self",)),
        (INTERNAL_STATE, "_UpdateHandler.__init__", ("self", "validate", "apply")),
    ),
    "minimax_m3": (
        (MEMORY_POOL, "MiniMaxSparseKVPool.__init__", None),
        (MEMORY_POOL, "MHATokenToKVPool._create_buffers_normal", ("self",)),
        *((MEMORY_POOL, f"MiniMaxSparseKVPool.{name}", ("self", "layer_id"))
          for name in ("get_key_buffer", "get_value_buffer", "get_kv_buffer")),
        (MEMORY_POOL, "MiniMaxSparseKVPool.set_kv_buffer", ("self", "layer", "loc", "cache_k", "cache_v")),
        (MEMORY_POOL, "_set_kv_buffer_impl", ("k", "v", "k_cache", "v_cache", "indices")),
        (MEMORY_POOL, "unwrap_write_loc", ("loc_info",)),
        (HISPARSE_POOL, "HiSparseMHAMainPool.__init__", None),
        (MINIMAX_BACKEND, "MiniMaxSparseAttnBackend._hisparse_swap_in_blocks",
         ("self", "forward_batch", "topk_idx", "layer_id")),
        (MINIMAX_BACKEND, "MiniMaxSparseAttnBackend.forward_decode", None),
        (MINIMAX_OPS, PREFILL, ("q", "k_cache", "v_cache")),
        (COORDINATOR, "HiSparseCoordinator.swap_in_selected_blocks",
         ("self", "req_pool_indices", "seq_lens", "top_k_blocks", "layer_id", "sparse_block_size")),
    ),
    "dsa": (
        (MEMORY_POOL, "MLATokenToKVPool._create_buffers", ("self",)),
        (MEMORY_POOL, "MLATokenToKVPool._write_mla_kv_buffer",
         ("self", "dst_buffer", "loc", "cache_k_nope", "cache_k_rope")),
        (HISPARSE_POOL, "HiSparseDSATokenToKVPool.__init__", None),
        (HISPARSE_POOL, "HiSparseDSATokenToKVPool.set_mla_kv_buffer",
         ("self", "layer", "loc_info", "cache_k_nope", "cache_k_rope")),
        (HISPARSE_POOL, "HiSparseDSATokenToKVPool.translate_loc_to_hisparse_device", ("self", "compressed_indices")),
        (MEMORY_POOL, "MLATokenToKVPool.get_key_buffer", ("self", "layer_id")),
        (MEMORY_POOL, "MLATokenToKVPool.get_value_buffer", ("self", "layer_id")),
        *((DSA_BACKEND, f"DeepseekSparseAttnBackend.{name}", ("self", "q", "k", "v", "layer", "forward_batch"))
          for name in ("forward_extend", "forward_decode")),
        ("kernels/ops/kvcache/hisparse.py", "copy_cache_planned_mla",
         ("miss_src", "miss_dst", "miss_count", "num_real_reqs", "host_cache", "device_buffer", "item_size_bytes",
          "num_blocks")),
        ("srt/mem_cache/index_key_cache.py", "IndexKeyCache.move", ("self", "tgt_loc", "src_loc")),
    ),
    "deepseek_v4": (
        (DSV4_POOL, "DeepSeekV4TokenToKVPool._make_kv_pool", ("self", "size", "page_size", "dtype", "layer_num",
                                                              "device", "enable_memory_saver", "global_page_size",
                                                              "cls", "kv_layout")),
        (DSV4_POOL, "DeepSeekV4SingleKVPool.create_buffer", ("self", "num_pages")),
        (DSV4_POOL, "DeepSeekV4SingleKVPool.get_key_buffer", ("self", "layer_id")),
        (DSV4_POOL, "DeepSeekV4SingleKVPool.set_key_buffer", ("self", "layer_id", "loc")),
        (DSV4_POOL, "DeepSeekV4SingleKVPool.set_key_buffer_fused", ("self", "layer_id", "loc")),
        (DSV4_POOL, "HiSparseC4DevicePool.__init__", None),
        *((DSV4_POOL, f"HiSparseC4DevicePool.{name}", ("self", "compressed_indices"))
          for name in ("translate_loc_to_hisparse_device", "_translate_loc_to_hisparse_device")),
        *((DSV4_POOL, f"HiSparseC4DevicePool.{name}", ("self", "layer_id", "loc"))
          for name in ("set_key_buffer", "set_key_buffer_fused")),
        (DSV4_POOL, "_num_dsv4_physical_kv_pages", ("size", "physical_page_size", "logical_page_size")),
        ("srt/models/deepseek_v4.py", "MQALayer.forward", ("self", "x", "positions", "forward_batch")),
        ("kernels/ops/kvcache/hisparse.py", "transfer_cache_dsv4_mla",
         ("src_ptrs", "dst_ptrs", "src_indices", "dst_indices")),
    ),
}


def _calls(node, attribute):
    import ast
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == attribute]


def _keywords(node, attribute):
    """Keyword names of each call of ``attribute`` in ``node``."""
    return [{k.arg for k in c.keywords} for c in _calls(node, attribute)]


def _assigns(node, attribute):
    import ast
    return any(isinstance(t, ast.Attribute) and t.attr == attribute
               for n in ast.walk(node) if isinstance(n, ast.Assign) for t in n.targets)


# (model, file, symbol, contract, predicate over the symbol's AST): stock call sites the hooks rely on.
CONTRACTS = (
    ("minimax_m3", MINIMAX_BACKEND, "MiniMaxSparseAttnBackend.forward_decode",
     "reads main KV through kv_pool.get_kv_buffer and swaps in through self._hisparse_swap_in_blocks",
     lambda n: bool(_calls(n, "get_kv_buffer")) and bool(_calls(n, "_hisparse_swap_in_blocks"))),
    ("dsa", DSA_BACKEND, "DeepseekSparseAttnBackend.forward_decode",
     "takes kv_cache from get_key_buffer before swap_in_selected_pages translates the top-k",
     lambda n: bool(_calls(n, "get_key_buffer")) and bool(_calls(n, "swap_in_selected_pages"))),
    ("deepseek_v4", DSV4_POOL, "DeepSeekV4TokenToKVPool._init_compressed_pools",
     "builds the C4 HiSparse pool through _make_kv_pool keywords size, page_size, layer_num, global_page_size, cls",
     lambda n: any(k >= {"size", "page_size", "layer_num", "global_page_size", "cls"}
                   for k in _keywords(n, "_make_kv_pool"))),
    ("deepseek_v4", DSV4_POOL, "DeepSeekV4TokenToKVPool.get_extra_key_buffer",
     "reads a C4 layer through its pool's get_key_buffer(compress_layer_id)",
     lambda n: bool(_calls(n, "get_key_buffer"))),
    ("deepseek_v4", DSV4_COMPRESSOR, "CompressorBackendMixin.forward_unified",
     "stores C4 records into get_extra_key_buffer at locations from _translate_loc_to_hisparse_device",
     lambda n: bool(_calls(n, "get_extra_key_buffer")) and bool(_calls(n, "_translate_loc_to_hisparse_device"))),
    ("deepseek_v4", DSV4_INDEXER, "C4IndexerBackendMixin.forward_c4_indexer",
     "decode swaps in by keyword with layer_id=compress_layer_id; prefill translates through c4_kv_pool",
     lambda n: any(k >= {"layer_id", "compressed_seq_lens"} for k in _keywords(n, "swap_in_selected_pages"))
     and bool(_calls(n, "translate_loc_to_hisparse_device"))),
    ("deepseek_v4", "srt/mem_cache/allocator/swa.py", "SWATokenToKVPoolAllocator.__init__",
     "keeps the paged allocator of full-attention tokens (the logical ceiling) in full_attn_allocator",
     lambda n: _assigns(n, "full_attn_allocator")),
    ("*", COORDINATOR, "HiSparseCoordinator.map_last_loc_to_buffer",
     "backs the previous token up through _eager_backup_previous_token before the forward",
     lambda n: bool(_calls(n, "_eager_backup_previous_token"))),
    ("*", COORDINATOR, "HiSparseCoordinator.admit_request_direct",
     "allocates the device buffer, then preloads short requests through _preload_to_device_buffer",
     lambda n: bool(_calls(n, "alloc_device_buffer")) and bool(_calls(n, "_preload_to_device_buffer"))),
)
PENDING_HARDWARE = ("sm80_vmm_map_unmap", "fused_route_self_check", "c4_page_transfer", "steady_graph_sets_capture",
                    "tp8_level_broadcast", "pd_decode_admission_fill", "serving_tpot_throughput_goodput",
                    "vllm_hybrid_hisparse_comparison", "nsys_transition_timeline")


def resolve_symbols(root, model):
    """AST check of every patched or relied-upon symbol and stock call contract; never imports SGLang."""
    import ast
    from pathlib import Path
    trees, results = {}, []

    def node_of(rel, symbol):
        path = Path(root) / rel
        if rel not in trees:
            trees[rel] = ast.parse(path.read_bytes(), filename=str(path)) if path.is_file() else None
        return None if trees[rel] is None else _find(trees[rel], symbol)

    for rel, symbol, params in (*SYMBOLS["*"], *SYMBOLS[model]):
        node = node_of(rel, symbol)
        status = "missing" if node is None else "ok"
        if params is not None and isinstance(node, ast.FunctionDef):
            names = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs][:len(params)]
            status = "ok" if tuple(names) == params else f"signature {names}"
        results.append(dict(file=rel, symbol=symbol, status=status))
    for owner, rel, symbol, contract, holds in CONTRACTS:
        if owner in ("*", model):
            node = node_of(rel, symbol)
            results.append(dict(file=rel, symbol=f"{symbol}: {contract}",
                                status="ok" if node is not None and holds(node) else "contract changed"))
    return results


# ---- worker state ------------------------------------------------------------------------------------------
_STATE = None


def _state():
    if _STATE is None:
        raise RuntimeError("runtime.elastic_device was not installed in this worker")
    return _STATE


class Deferred(Exception):
    """A transition that does not fit yet, raised before it changed any state; the worker keeps serving."""


class Ceiling:
    """Capacity of one stock paged allocator: only pages 1..ceiling are handed out. Pages above it are parked
    (they exist in the virtual reservation but are not backed); ``clear`` keeps the ceiling."""

    def __init__(self, allocator, torch):
        self.a, self.torch = allocator, torch
        self.ceiling = allocator.num_pages
        stock_clear = type(allocator).clear
        ceiling = self

        def clear():
            stock_clear(allocator)
            ceiling._clip()
        allocator.clear = clear

    def _free(self):
        # Callers only read this tensor. Keep the allocator-owned view when no merge is needed.
        if not self.a.staged_pages:
            return self.a.free_pages
        return self.torch.cat((self.a.free_pages, *self.a.staged_pages))

    def _clip(self):
        free = self._free()
        self.a.free_pages = self.torch.sort(free[free <= self.ceiling])[0]
        self.a.staged_pages, self.a.num_staged_pages = [], 0

    def tokens(self):
        return self.ceiling * self.a.page_size

    def used_tokens(self):
        return self.tokens() - self.a.available_size()

    def _peak_page(self):
        t = self.torch
        free = self._free()
        # Parked pages above the ceiling map to a discarded sentinel. A fixed-shape
        # reduction avoids the implicit CUDA synchronizations of bool masks/nonzero.
        live = t.arange(self.ceiling + 2, dtype=free.dtype, device=free.device)
        live[free.clamp(max=self.ceiling + 1).long()] = 0
        return live[:-1].max()

    def _peak_tokens_from_page(self, top):
        return (top + 1) * self.a.page_size if top else 0

    def peak_tokens(self):
        """One past the highest live location (a device reduction and one host sync)."""
        return self._peak_tokens_from_page(self._peak_page().item())

    def peak_tokens_together(self, other):
        """Read both peak pages with one host transfer when their tensors share a device."""
        first, second = self._peak_page(), other._peak_page()
        if first.device == second.device:
            first_page, second_page = self.torch.stack((first, second)).tolist()
        else:
            first_page, second_page = first.item(), second.item()
        return self._peak_tokens_from_page(first_page), other._peak_tokens_from_page(second_page)

    def live_pages_above(self, pages):
        t = self.torch
        free = self._free()
        have = t.zeros(self.ceiling + 1, dtype=t.bool, device=free.device)
        have[free[free <= self.ceiling]] = True
        above = t.arange(pages + 1, self.ceiling + 1, device=free.device)
        return above[~have[above]].tolist()

    def set(self, tokens, *, moves=None):
        """Move the ceiling to ``tokens`` (a page multiple). Growing adds the parked pages; shrinking needs the
        pages above the new ceiling to be free, after ``moves`` relocated the live ones to free pages below."""
        t, page = self.torch, self.a.page_size
        pages = tokens // page
        if pages > self.a.num_pages:
            raise ValueError(f"ceiling {tokens} exceeds the allocator's {self.a.num_pages * page} tokens")
        old = self.ceiling
        if pages == old:
            # need_sort allocators release into staged_pages and consume a sorted prefix.
            # Other allocators can prepend unsorted frees, so retain the existing ordering guarantee.
            if self.a.staged_pages or not getattr(self.a, "need_sort", True):
                self.a.free_pages = t.sort(self._free())[0]
                self.a.staged_pages, self.a.num_staged_pages = [], 0
            return
        if pages > old:
            extra = t.arange(old + 1, pages + 1, dtype=self.a.free_pages.dtype, device=self.a.free_pages.device)
            self.ceiling = pages
            self.a.free_pages = t.sort(t.cat((self._free(), extra)))[0]
            self.a.staged_pages, self.a.num_staged_pages = [], 0
            return
        free = self._free()
        if moves:
            taken = t.tensor([n for _, n in moves], dtype=free.dtype, device=free.device)
            freed = t.tensor([o for o, _ in moves], dtype=free.dtype, device=free.device)
            free = t.cat((free[~t.isin(free, taken)], freed))
        live = old - pages - int(((free > pages) & (free <= old)).sum())
        if live:
            raise RuntimeError(f"{live} live pages sit above the new ceiling {pages}")
        self.ceiling = pages
        self.a.free_pages = t.sort(free[free <= pages])[0]
        self.a.staged_pages, self.a.num_staged_pages = [], 0

    def plan_moves(self, pages):
        """[(live page above ``pages``, free page at or below it)] for compaction, or None if too few free."""
        live = self.live_pages_above(pages)
        free = self._free()
        low = self.torch.sort(free[free <= pages])[0].tolist()
        if len(low) < len(live):
            return None
        return list(zip(live, low[:len(live)]))


class Runtime:
    """Everything one worker needs after the coordinator binds: memory, device state, controller, graphs."""

    def __init__(self, state, coordinator, *, torch, dist):
        self.st, self.c, self.torch, self.dist = state, coordinator, torch, dist
        cfg = state["config"]
        self.cfg, self.mode = cfg, cfg.mode
        self.memory = state["memory"]
        a = coordinator.token_to_kv_pool_allocator
        logical = a.logical_attn_allocator          # DeepSeek-V4: an SWA allocator; only its full side is capped
        self.logical = Ceiling(getattr(logical, "full_attn_allocator", logical), torch)
        self.hot = Ceiling(a.hisparse_attn_allocator, torch)
        self.group = coordinator.tp_group                  # the coordinator's CPU (Gloo) TP group
        self.rank = dist.get_rank(group=self.group)
        self.steps, self.last_tick, self.step_ms = 0, None, []
        self.idle_head, self.idle_polls = None, 0
        self.pinned_level, self.receipts = None, []
        self.captured = set()
        self.capture_level = None
        self.capture_route = None
        self.smooth_capture_started = False
        self.decoding, self.layer = False, None
        layout = self.memory.layout
        geometry = ep.Geometry(layout, len(self.memory.handles), coordinator.padded_buffer_size,
                               state["max_running"], hot_min=coordinator.padded_buffer_size)
        profile = ep.load_profile(cfg, state["repo_root"])
        self.controller = ep.Controller(cfg, geometry, ep.CostModel(profile))
        # Hot rows cost chunks only for offloaded layers; with none offloaded start at the stock hot pool.
        start_hot = layout.hot_rows if not cfg.offloaded(cfg.controller["initial_level"]) else \
            min(layout.hot_rows, geometry.hot_per_request * min(state["max_running"], 16))
        first = self.controller.initial(hot_rows=start_hot)
        self.level, self.tokens, self.hot_rows = first.level, first.tokens, first.hot_rows
        self.memory.resize(tokens=self.tokens, hot_rows=self.hot_rows, offloaded=cfg.offloaded(self.level))
        self.logical.set(self._align(self.tokens, self.logical))
        self.hot.set(self._align(self.hot_rows, self.hot))
        self.kv = state["make_kv"](self)
        self.kv.publish_stale(self._stale())
        self.admission, self.stock_running = None, None
        self.pending_overlap_result = False
        self.fill_job = None            # smooth backfill in flight: (target level, pool indices, layers)
        self.held = []                  # PD requests whose resident-layer fill is still copying

    @staticmethod
    def _align(tokens, ceiling):
        page = ceiling.a.page_size
        return min(tokens // page * page, ceiling.a.num_pages * page)

    @contextmanager
    def decode_context(self):
        """A decode forward: smooth-mode getters return the whole combined buffer and stores use route rows."""
        self.decoding = True
        try:
            yield
        finally:
            self.decoding = False

    @contextmanager
    def layer_context(self, layer):
        """The layer whose attention runs now (DSA location translation has no layer argument)."""
        self.layer = layer
        try:
            yield
        finally:
            self.layer = None

    def layer_mode(self, layer):
        """Mode a forward should trace for ``layer``: the capture level during a steady graph capture."""
        level = self.level if self.capture_level is None else self.capture_level
        return ekv.OFFLOADED if layer in self.cfg.offloaded(level) else ekv.RESIDENT

    def has_resident_fastpath(self):
        # Other model families need their own consumer/shared-index validation.
        # An always-offloaded layer means there is no all-resident state.
        return (self.mode == "smooth" and self.cfg.model == "minimax_m3"
                and self.cfg.features.get("resident_fastpath", False)
                and not self.cfg.always_offload)

    def resident_fastpath(self):
        """One predicate for graph keys, views, stores and swap routing. During paced backfill the generic
        graph stays active until _finish_fill has fenced copies and committed the new modes."""
        if not self.has_resident_fastpath():
            return False
        route = getattr(self, "capture_route", None)
        if route is not None:
            return route == "resident"
        return not self.cfg.offloaded(self.level) and self.fill_job is None

    def smooth_route(self, layer):
        return (self.mode == "smooth" and self.decoding and layer in self.cfg.managed
                and not self.resident_fastpath())

    def _stale(self):
        if not self.cfg.feature("stale_hits"):
            return {}
        return {self.kv.index[layer]: self.memory.stale_rows(layer) for layer in self.cfg.managed
                if layer in self.kv.index}

    # ---- observation and decision ------------------------------------------------------------------------
    def observe(self, scheduler):
        batch = scheduler.running_batch
        reqs = [] if batch is None or batch.is_empty() else batch.reqs
        waiting = list(scheduler.waiting_queue)
        prealloc = getattr(scheduler, "disagg_decode_prealloc_queue", None)
        transfer = getattr(scheduler, "disagg_decode_transfer_queue", None)
        candidates = (*waiting, *self.held, *(req for _, req in self.kv.fills),
                      *getattr(transfer, "queue", ()), *getattr(prealloc, "retracted_queue", ()),
                      *getattr(prealloc, "queue", ()))
        seen = {req.rid for req in reqs}
        queued = []
        for item in candidates:
            req = getattr(item, "req", item)
            if req.rid not in seen:
                queued.append(req)
                seen.add(req.rid)
        busy = bool(self.c.has_ongoing_staging() or getattr(scheduler, "chunked_req", None) is not None
                    or self.fill_job is not None and self.mode == "steady")
        step_ms = sum(self.step_ms) / len(self.step_ms) if self.step_ms else None
        self.step_ms = []
        eligible = queued[:self.controller.geometry.max_running]
        lengths = [len(r.origin_input_ids) + len(r.output_ids) for r in (reqs or eligible)]
        page = self.logical.a.page_size
        horizon = self.cfg.controller["horizon_steps"]
        unallocated = []
        for req in eligible if prealloc is not None else ():
            # Only device KV with a live request row is included in allocator usage.
            allocated = req.kv.kv_allocated_len if req.kv.req_pool_idx is not None else 0
            target = len(req.origin_input_ids) + len(req.output_ids) + horizon
            unallocated.append(max(0, ((target + page - 1) // page
                                       - (allocated + page - 1) // page) * page))
        chunk = getattr(scheduler, "chunked_prefill_size", None) or 0
        decode_node = prealloc is not None
        prefill = 0 if decode_node or not waiting else len(waiting[0].origin_input_ids)
        prefill = min(prefill, chunk) if chunk > 0 else prefill
        if self.cfg.feature("combined_peak_readback"):
            tokens_peak, hot_peak = self.logical.peak_tokens_together(self.hot)
        else:
            tokens_peak, hot_peak = self.logical.peak_tokens(), self.hot.peak_tokens()
        return ep.Observation(
            step=self.steps, level=self.level, tokens=self.logical.tokens(),
            tokens_used=self.logical.used_tokens(), tokens_peak=tokens_peak,
            hot_rows=self.hot.tokens(), hot_used=self.hot.used_tokens(), hot_peak=hot_peak,
            running=len(reqs), mean_context=sum(lengths) / len(lengths) if lengths else 1.0,
            waiting=len(queued), waiting_tokens=sum(len(r.origin_input_ids) for r in queued[:256]),
            step_ms=step_ms, busy=busy, prefill_rows=-(-prefill // self.c.compress_ratio),
            waiting_unallocated=tuple(unallocated) if decode_node else None)

    def _broadcast(self, payload):
        if self.dist.get_world_size(group=self.group) == 1:
            return payload
        box = [payload if self.rank == 0 else None]
        self.dist.broadcast_object_list(box, src=self.dist.get_global_rank(self.group, 0), group=self.group)
        return box[0]

    def _agree_min(self, value):
        if self.dist.get_world_size(group=self.group) == 1:
            return value
        box = self.torch.tensor([value], dtype=self.torch.int64)
        self.dist.all_reduce(box, op=self.dist.ReduceOp.MIN, group=self.group)
        return int(box.item())

    def _release_filled(self, scheduler):
        """PD decode: requests stay out of the waiting queue until their resident-layer fill finished on every
        rank (FIFO, one agreed count; every rank admitted the same requests), so no decode step waits for a
        long host-to-device copy."""
        kv = self.kv
        if not kv.fills:
            self.held.clear()
            return
        if self.st.get("file_handoff") in ("b8", "b8-overlap", "b8-overlap-tp8", "b8-overlap-tp4"):
            # The file receiver synchronizes each imported request, then publishes
            # the entire ordered wave after its own TP vote.
            del kv.fills[:kv.ready()]
            return
        self.held = [req for _, req in kv.fills]
        pending = {id(req) for req in self.held}
        scheduler.waiting_queue[:] = [r for r in scheduler.waiting_queue if id(r) not in pending]
        done = self._agree_min(kv.ready())
        scheduler.waiting_queue.extend(req for _, req in kv.fills[:done])
        del kv.fills[:done]
        self.held = [req for _, req in kv.fills]

    def tick(self, scheduler, last_batch=None):
        """Between batches: count decode steps, and every ``interval_steps`` let rank 0 decide and every rank
        apply the decision (a paced smooth backfill advances on every step)."""
        # Queued results keep the original batch's physical out_cache_loc values until
        # process_batch_result runs. Do not compact those addresses behind its back.
        self.pending_overlap_result = bool(getattr(scheduler, "enable_overlap", False)
                                           and getattr(scheduler, "result_queue", ()))
        if self.stock_running is None:
            self.stock_running = scheduler.max_running_requests
        now = time.monotonic()
        last = last_batch if last_batch is not None else getattr(scheduler, "last_batch", None)
        decoded = last is not None and last.forward_mode.is_decode()
        if decoded:
            self.steps += 1
            if self.rank == 0 and self.last_tick is not None:
                self.step_ms.append(1e3 * (now - self.last_tick))
        self.last_tick = now
        self._release_filled(scheduler)
        if self.fill_job is not None:
            self._advance_fill(scheduler)
        interval = self.cfg.controller["interval_steps"]
        due = decoded and self.steps % interval == 0
        prealloc = getattr(getattr(scheduler, "disagg_decode_prealloc_queue", None), "queue", ())
        transfer = getattr(getattr(scheduler, "disagg_decode_transfer_queue", None), "queue", ())
        queue = scheduler.waiting_queue or self.held or transfer or prealloc
        batch = scheduler.running_batch
        # A blocked head may never produce a decode. Retry after busy or deferred decisions.
        if not decoded and queue and (batch is None or batch.is_empty()):
            head = queue[0]
            if self.idle_head is not head:
                self.idle_head, self.idle_polls = head, 0
            due = self.idle_polls % max(2, interval) == 0
            self.idle_polls += 1
        else:
            self.idle_head, self.idle_polls = None, 0
        if not due:
            return
        decision = None
        if self.rank == 0:
            obs = self.observe(scheduler)
            if self.pinned_level is None:
                d = self.controller.tick(obs)
            else:
                d = self.pinned(obs)
            decision = dict(level=d.level, tokens=d.tokens, hot_rows=d.hot_rows, admission=d.admission_cap,
                            reason=d.reason, step=obs.step)
        decision = self._broadcast(decision)
        if decision is not None:
            self.apply(decision, scheduler)

    def pinned(self, obs):
        """The operating point of the level an operator pinned (``POST /set_internal_state``); the current state
        while the live KV does not fit that level yet."""
        level = self.pinned_level
        if level == obs.level:
            return ep.Decision(level, obs.tokens, obs.hot_rows, None, "pinned")
        hot = max(obs.hot_peak, self.controller._hot_rows_for(obs, max(1, obs.running)))
        tokens = self.controller.capacity(level, hot)
        floor = obs.tokens_used if self.cfg.feature("compaction") else obs.tokens_peak
        if tokens < floor + obs.running * self.cfg.controller["horizon_steps"]:
            return ep.Decision(obs.level, obs.tokens, obs.hot_rows, None, f"pinned level {level} does not fit yet")
        return ep.Decision(level, tokens, hot, None, f"pinned to level {level}")

    def apply(self, decision, scheduler):
        stock = self.stock_running or self.st["max_running"]
        self.admission = decision["admission"]
        scheduler.max_running_requests = stock if self.admission is None else max(1, min(stock, self.admission))
        level, tokens, hot = decision["level"], decision["tokens"], decision["hot_rows"]
        if (level, tokens, hot) == (self.level, self.logical.tokens(), self.hot.tokens()) or \
                self.fill_job and level != self.level:      # a paced backfill finishes before the next level
            return
        start = time.monotonic()
        try:
            if level > self.level:
                record = self.offload(level, tokens, hot)
            elif level < self.level:
                record = self.backfill(level, tokens, hot, scheduler)
            else:
                aligned = self._align(tokens, self.logical)
                self._require(self._can_shrink(aligned), "live pages above the new ceiling")
                self._require(self._room(self._align(self._hot_floor(hot), self.hot), self.cfg.offloaded(level),
                                         self._filling()) >= aligned, "the chunk pool cannot back that many tokens")
                record = self.resize(tokens, hot)
            status = "committed"
        except Deferred as why:          # checked before any state changed: the next tick decides again
            record, status = dict(reason=str(why)), "deferred"
        except Exception as error:      # every rank fails the same transition: stop the worker group loudly
            record, status = dict(error=f"{type(error).__name__}: {error}"), "failed"
            raise
        finally:
            self._receipt(decision, status, time.monotonic() - start, locals().get("record"))

    def _receipt(self, decision, status, seconds, record):
        entry = dict(event="hisparse_elastic_transition", status=status, mode=self.mode, level=self.level,
                     tokens=self.logical.tokens(), hot_rows=self.hot.tokens(), decision=decision,
                     seconds=round(seconds, 6), detail=record, free_chunks=self.memory.free_chunks)
        self.receipts.append(entry)
        emit(entry, self.rank)

    # ---- transitions -------------------------------------------------------------------------------------
    def _sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    @staticmethod
    def _require(ok, reason):
        if not ok:
            raise Deferred(reason)

    def _room(self, hot, offloaded, filling=()):
        """Logical tokens the chunk pool backs in a state (-1 when not even the hot rows fit)."""
        return self.memory.layout.max_tokens_for(len(self.memory.handles), hot_rows=hot, offloaded=offloaded,
                                                 filling=filling)

    def _can_shrink(self, tokens):
        """The logical ceiling can drop to ``tokens``: no live page above it, or compaction can move them down."""
        if tokens >= self.logical.tokens():
            return True
        moves = self.logical.plan_moves(tokens // self.logical.a.page_size)
        return moves is not None and (not moves or self.cfg.feature("compaction") and not self.pending_overlap_result)

    def _hot_floor(self, hot):
        """Hot rows never drop below the highest live device-buffer row."""
        page = self.hot.a.page_size
        return max(hot, -(-self.hot.peak_tokens() // page) * page)

    def resize(self, tokens, hot):
        """Same level: lower the ceilings that shrink (compaction moves live pages down first), move the backing
        in one step (freed chunks back the grown regions), then raise the ceilings that grow."""
        tokens, hot = self._align(tokens, self.logical), self._align(self._hot_floor(hot), self.hot)
        moved = self._shrink_ceilings(tokens, hot)
        changed = self.memory.resize(tokens=tokens, hot_rows=hot, offloaded=self.cfg.offloaded(self.level),
                                     filling=self._filling())
        self.logical.set(tokens)
        self.hot.set(hot)
        self.kv.publish_stale(self._stale())
        return dict(compacted_pages=moved, memory=changed)

    def _filling(self):
        return () if self.fill_job is None else self.fill_job[2]

    def _shrink_ceilings(self, tokens, hot):
        moved = 0
        if tokens < self.logical.tokens():
            pages = tokens // self.logical.a.page_size
            moves = self.logical.plan_moves(pages)
            if moves is None:
                raise RuntimeError("compaction needs more free logical pages than exist below the new ceiling")
            if moves and not self.cfg.feature("compaction"):
                raise RuntimeError("live pages above the new ceiling and features.compaction is off")
            if moves:
                self._sync()
                buffers, movers = self.st["compaction_buffers"](self)
                moved = self.kv.compact(moves, self.logical.a.page_size, buffers,
                                        self.c.mem_pool_device.full_to_hisparse_device_index_mapping, movers)
                self.kv.stale_limit.zero_()       # pages moved under the stale regions: no more stale reads
            self.logical.set(self._align(tokens, self.logical), moves=moves)
        if hot < self.hot.tokens():
            if self.hot.live_pages_above(hot // self.hot.a.page_size):
                raise RuntimeError("live hot rows above the new hot ceiling")
            self.hot.set(self._align(hot, self.hot))
        return moved

    def offload(self, level, tokens, hot):
        """Resident -> offloaded for the next groups: flush their newest records to host, back their hot rows,
        warm them from the resident rows, publish the modes, then let the freed resident chunks back more
        logical tokens."""
        cfg, kv = self.cfg, self.kv
        leaving = sorted(cfg.offloaded(level) - cfg.offloaded(self.level))
        indices = [kv.index[layer] for layer in leaving]
        tokens, hot = self._align(tokens, self.logical), self._align(self._hot_floor(hot), self.hot)
        warm_tokens = min(tokens, self.logical.tokens())
        self._require(self._room(hot, cfg.offloaded(level)) >= tokens and self._can_shrink(warm_tokens),
                      f"level {level} does not fit {tokens} tokens and {hot} hot rows yet")
        self._sync()
        self.c.wait_for_pending_backup()
        kv.flush_newest(indices)
        moved = self._shrink_ceilings(warm_tokens, min(hot, self.hot.tokens()))
        self._sync()
        state = dict(tokens=self.logical.tokens(), hot_rows=hot, offloaded=cfg.offloaded(level))
        # Back the new hot regions without reclaiming the leaving layers' resident rows the warm copy reads;
        # when only those chunks are left, warm from host (complete after the flush) instead.
        source = "device" if self.memory.plan(**state, protect=leaving) is not None else "host"
        self.memory.resize(**state, protect=leaving if source == "device" else ())
        self.hot.set(hot)
        warmed = kv.warm(indices, source=source, long_hits=cfg.feature("warm_start"))
        self._sync()
        if self.mode == "steady":
            self.ensure_graphs(level)
        kv.set_modes(cfg.offloaded(level))
        self.level = level
        detail = self.resize(tokens, hot)
        return dict(leaving=leaving, warmed_rows=warmed, warm_source=source, compacted_first=moved, **detail)

    def _stale_bounds(self, layers):
        """Backed rows of each layer's inactive resident region: a backfill skips records still valid there."""
        return {self.kv.index[layer]: self.memory.stale_rows(layer) for layer in layers}

    def backfill(self, level, tokens, hot, scheduler):
        """Offloaded -> resident for the last groups, refilled from host, skipping records still valid in their
        stale rows. Steady stops decode: flush the newest records, swap the regions (hot released, resident
        backed) and copy everything before the next batch. Smooth keeps decoding: both regions stay backed
        while the copy is paced across steps (``_advance_fill``); the modes flip once it completes. The
        logical ceiling first drops to what the copy state can back."""
        cfg, kv = self.cfg, self.kv
        returning = sorted(cfg.offloaded(self.level) - cfg.offloaded(level))
        indices = [kv.index[layer] for layer in returning]
        state = dict(offloaded=cfg.offloaded(level)) if self.mode == "steady" else \
            dict(offloaded=cfg.offloaded(self.level), filling=returning)
        target = min(self._align(tokens, self.logical), self.logical.tokens(),
                     self._align(max(0, self._room(self.hot.tokens(), **state)), self.logical))
        self._require(target > 0 and self._can_shrink(target), f"level {level} does not fit the live KV yet")
        self._sync()
        self.c.wait_for_pending_backup()
        moved = self._shrink_ceilings(target, self.hot.tokens())
        if self.mode == "steady":
            kv.flush_newest(indices)
            self._sync()
        bounds = self._stale_bounds(returning)
        self.memory.resize(tokens=self.logical.tokens(), hot_rows=self.hot.tokens(), **state)
        kv.begin_fill(indices)
        self.fill_job = (level, indices, returning, bounds)
        if self.mode == "smooth":
            return dict(returning=returning, compacted_pages=moved, paced=True)
        left = kv.fill(indices, stale_rows=bounds)
        if left:
            raise RuntimeError(f"steady backfill left {left} records")
        return dict(returning=returning, compacted_first=moved, **self._finish_fill(tokens, hot))

    def _advance_fill(self, scheduler):
        """Smooth backfill: one paced step of host-to-device copies; on the last one, the newest records come
        from the hot rows and the modes flip."""
        level, indices, returning, bounds = self.fill_job
        step = self.step_ms[-1] if self.step_ms else 20.0
        # fill applies this budget to each returning layer.
        layer_bytes = len(indices) * self.kv.record_bytes() if self.rank == 0 else 0
        budget = self._broadcast(ep.backfill_rows_per_step(self.cfg, step, layer_bytes) if self.rank == 0 else None)
        # hosted advances as soon as asynchronous D2H is submitted in either scheduler mode.
        self.c.wait_for_pending_backup()
        left = self.kv.fill(indices, budget=budget, stale_rows=bounds)
        if not self._agree_min(int(left == 0)):
            return
        self._sync()
        self.c.wait_for_pending_backup()
        self.kv.fill(indices, stale_rows=bounds)            # records backed up while the copy ran
        self.kv.catch_up(indices)
        decision = dict(level=level, tokens=self.logical.tokens(), hot_rows=self.hot.tokens(),
                        admission=self.admission, reason="backfill complete", step=self.steps)
        start = time.monotonic()
        detail = self._finish_fill(self.logical.tokens(), self.hot.tokens())
        self._receipt(decision, "committed", time.monotonic() - start, detail)

    def _finish_fill(self, tokens, hot):
        level, indices, returning, _ = self.fill_job
        self._sync()
        if self.mode == "steady":
            self.ensure_graphs(level)
        self.kv.set_modes(self.cfg.offloaded(level))
        self.level, self.fill_job = level, None
        tokens = min(tokens, self.controller.capacity(level, self.hot.tokens()))
        detail = self.resize(tokens, hot)
        return dict(filled_layers=returning, **detail)

    # ---- steady-mode graph sets --------------------------------------------------------------------------
    def precapture(self, runner):
        """Steady mode at start-up, before any request: capture the graph set of every
        ``memory.precapture_levels`` level and the start level, each over a minimal backing of that level's
        regions (capture forwards touch only the padding rows), then restore the start-up state."""
        cfg, page = self.cfg, self.logical.a.page_size
        try:
            for level in sorted(set(cfg.precapture_levels()) | {self.level}):
                self.memory.resize(tokens=page, hot_rows=page, offloaded=cfg.offloaded(level), keep_stale=False)
                self.capture(runner, [level])
        finally:
            self.memory.resize(tokens=self.logical.tokens(), hot_rows=self.hot.tokens(),
                               offloaded=cfg.offloaded(self.level), keep_stale=False)
            self.kv.publish_stale(self._stale())

    def ensure_graphs(self, level):
        runner = self.st.get("graph_runner")
        if runner is None or level in self.captured:
            return
        self.capture(runner, [level])

    def capture(self, runner, levels):
        stock = self.st["stock_capture"]
        for level in levels:
            self.capture_level = level
            try:
                stock(runner)
            finally:
                self.capture_level = None
            self.captured.add(level)

    def graph_key(self, shape_key):
        if self.has_resident_fastpath():
            return ("hisparse-elastic-smooth", "resident" if self.resident_fastpath() else "generic", shape_key)
        if self.mode != "steady":
            return shape_key
        level = self.level if self.capture_level is None else self.capture_level
        return ("hisparse-elastic", level, shape_key)

    def precapture_smooth(self, runner):
        """Two graph families, captured once before requests exist. The generic family retains device routing
        for every mixed state; the resident family uses stock logical-row reads and writes. Keep the same
        VMM address reservations/base anchors and restore the configured initial backing even on failure."""
        if not self.has_resident_fastpath():
            raise RuntimeError("smooth resident graph was requested without an eligible configuration")
        if (getattr(self, "smooth_capture_started", False) or self.kv.live or self.kv.fills
                or self.fill_job is not None):
            raise RuntimeError("smooth graph families must be captured once, before any live request or fill")
        self.smooth_capture_started = True
        page, stock = self.logical.a.page_size, self.st["stock_capture"]
        try:
            self.capture_route = "generic"
            stock(runner)
            self.memory.resize(tokens=page, hot_rows=page, offloaded=frozenset(), keep_stale=False)
            self.capture_route, self.capture_level = "resident", 0
            stock(runner)
        finally:
            self.capture_route, self.capture_level = None, None
            self.memory.resize(tokens=self.logical.tokens(), hot_rows=self.hot.tokens(),
                               offloaded=self.cfg.offloaded(self.level), keep_stale=False)
            self.kv.publish_stale(self._stale())


# ---- VMM buffers of the HiSparse device pool ---------------------------------------------------------------
class Factory:
    """Builds the HiSparse device pool's per-layer buffers as VMM reservations while the stock constructor runs.
    Stock code keeps seeing its usual hot buffers (``[size + page, ...]`` token rows, or the C4 page buffer);
    ``seal`` creates a chunk pool of exactly the bytes those stock buffers would have allocated. ``max_tokens``
    and ``page_tokens`` are logical tokens, ``hot_rows`` hot-allocator locations."""

    def __init__(self, state, torch, *, max_tokens, hot_rows, page_tokens, layers, chunk_bytes):
        self.state, self.torch, self.layers = state, torch, tuple(layers)
        layout = em.Layout([], chunk_bytes=chunk_bytes, max_tokens=max_tokens, hot_rows=hot_rows,
                           page_tokens=page_tokens)
        backend = state.get("backend") or (em.CudaVmmBackend(torch) if torch.cuda.is_available()
                                           else em.CpuBackend(torch))
        self.memory = em.ElasticMemory(layout, backend, torch=torch)
        self.stock_bytes, self.index_stock_bytes, self.views, self.made = 0, 0, {}, 0

    @classmethod
    def tokens(cls, state, torch, *, size, ratio, page, layers):
        """Token-row pools (MiniMax main KV, DSA latent): ``size`` hot rows, ``size * ratio`` logical tokens."""
        factory = cls(state, torch, max_tokens=size * ratio, hot_rows=size, page_tokens=page, layers=layers,
                      chunk_bytes=state["chunk_bytes"])
        factory.size, factory.page = size, page
        return factory

    def buffer(self, part, layer, row_shape, dtype, *, stock_rows=None, pad_rows=None, tokens_per_row=1,
               locs_per_row=1):
        """Hot view (the stock buffer's ``stock_rows`` rows, ``size + page`` by default) of a new combined buffer;
        the resident and full views and the resident region's first location are recorded."""
        t = self.torch
        stock_rows = self.size + self.page if stock_rows is None else stock_rows
        row_bytes = int(t.Size(row_shape).numel()) * t._utils._element_size(dtype)
        spec = em.BufferSpec(f"{part}{layer}", row_bytes, em.SWITCHABLE, layer=layer,
                             pad_rows=self.page if pad_rows is None else pad_rows, tokens_per_row=tokens_per_row,
                             locs_per_row=locs_per_row, shape=tuple(row_shape), dtype=str(dtype).replace("torch.", ""))
        buf = self.memory.add(spec)
        if buf.hot_offset < stock_rows:
            raise RuntimeError(f"{spec.name}: the hot region is smaller than the stock buffer")
        full = self.memory.view(spec.name)
        self.views[(layer, part)] = dict(full=full, hot=full[:stock_rows], resident=full[buf.hot_offset:],
                                         hot_offset=buf.hot_offset * locs_per_row)
        self.stock_bytes += stock_rows * row_bytes
        self.made += 1
        return self.views[(layer, part)]["hot"]

    def seal(self):
        chunk = self.memory.layout.chunk
        # Preserve the old main-pool rounding before folding in the stock index.
        chunks = (self.stock_bytes - self.index_stock_bytes) // chunk + self.index_stock_bytes // chunk
        explicit_budget = os.environ.get("MINIMAX_GPU_KV_BUDGET_BYTES")
        if explicit_budget is not None:
            # Pool geometry was sized by KVCacheConfigurator from the same byte
            # target. Include the index pool; do not silently add it on top.
            if not self.state["config"].features.get("index_vmm", False):
                raise ValueError("explicit elastic byte budget requires index_vmm")
            target = int(explicit_budget)
            if target <= 0 or target % chunk:
                raise ValueError("elastic byte budget must be a positive VMM chunk multiple")
            chunks = target // chunk
        self.memory.seal(chunks)
        return chunks


def _runtime():
    return _state().get("runtime")


def _view(layer, part):
    """The tensor a stock caller should see for ``layer``: the whole combined buffer inside a smooth decode
    forward (route rows), else the view of the layer's current (or capture) mode."""
    st, rt = _state(), _runtime()
    views = st["views"][(layer, part)]
    if rt is None:
        return views["hot"]
    if rt.smooth_route(layer):
        return views["full"]
    return views["resident"] if rt.layer_mode(layer) == ekv.RESIDENT else views["hot"]


def _store_target(layer, raw):
    """(rows, view name) of a store into ``layer``, or None for the stock offloaded path."""
    rt = _runtime()
    if rt is None:
        return None
    if rt.smooth_route(layer):
        return rt.kv.store_rows(rt.kv.index[layer], raw), "full"
    if rt.layer_mode(layer) == ekv.RESIDENT:
        return raw, "resident"
    return None


# ---- MiniMax-M3 ---------------------------------------------------------------------------------------------
def _resident_fused_store(pool, layer, loc, cache_k, cache_v, cache_idx_k, cache_idx_v,
                          k_scale=None, v_scale=None, idx_k_scale=None, idx_v_scale=None):
    """Reuse the pinned native fused store, changing only the resident main-cache addresses.
    Stock disables this optimization for every HiSparse layer because its main addresses are normally hot.
    Generic smooth/offloaded paths retain their native separate stores; unsupported layouts also fall back.
    """
    rt = _runtime()
    layer_id = layer.layer_id
    if (rt is None or not rt.cfg.features.get("resident_fused_store", False)
            or layer_id not in _state()["eligible"] or rt.layer_mode(layer_id) != ekv.RESIDENT
            or rt.smooth_route(layer_id)):
        return False
    index = pool.index_k_pool if cache_idx_v is None else pool.index_kv_pool
    scales = (k_scale, v_scale, idx_k_scale) + (() if cache_idx_v is None else (idx_v_scale,))
    main = pool.main_pool
    if (not all(v is None or v == 1.0 for v in scales)
            or main.dtype != main.store_dtype or cache_k.dtype != main.dtype or cache_v.dtype != main.dtype
            or main.kv_cache_layout != "nhd" or getattr(main, "use_hnd", False)
            or cache_idx_v is not None and cache_idx_v.dtype != cache_idx_k.dtype):
        return False
    if index is None or not pool._can_fuse_kv_index_store(
            index, cache_k, cache_idx_k, all(v is None or v == 1.0 for v in scales)):
        return False
    memory_mod = importlib.import_module("sglang.srt.mem_cache.memory_pool")
    if memory_mod.write_loc_is_physical(loc):
        return False
    op = importlib.import_module("sglang.kernels.ops.kvcache.minimax_store_kv_index").store_kv_index
    raw, _, _ = memory_mod.unwrap_write_loc(loc)
    if cache_idx_v is None:
        ik, iv = pool.get_index_k_buffer(layer_id), None
    else:
        ik, iv = pool.get_index_kv_buffer(layer_id)
    pool._wait_for_layer(layer_id)
    op(cache_k.flatten(1), cache_v.flatten(1), _view(layer_id, "k").flatten(1),
       _view(layer_id, "v").flatten(1), cache_idx_k.flatten(1), ik.flatten(1),
       None if cache_idx_v is None else cache_idx_v.flatten(1), None if iv is None else iv.flatten(1), raw,
       num_kv_heads=pool.main_pool.head_num,
       head_bytes=pool.main_pool.head_dim * pool.main_pool.dtype.itemsize)
    return True


def _minimax_pool(state, torch):
    """Use combined main buffers and optionally share their chunk pool with the K-only index."""
    import inspect
    memory_mod = importlib.import_module("sglang.srt.mem_cache.memory_pool")
    main_cls = importlib.import_module("sglang.srt.mem_cache.hisparse_memory_pool").HiSparseMHAMainPool
    pool_cls, mha_cls, originals = memory_mod.MiniMaxSparseKVPool, memory_mod.MHATokenToKVPool, {}
    signature = inspect.signature(pool_cls.__init__)

    def create_buffers(self):
        factory = state.get("factory")
        if factory is None or not isinstance(self, main_cls):
            return originals["_create_buffers_normal"](self)
        if self.kv_cache_layout != "nhd" or getattr(self, "use_hnd", False) or self.post_capture_active:
            raise RuntimeError("elastic layers need plain NHD main-KV rows without post-capture VA backing")
        if self.layer_num != len(factory.layers):
            raise RuntimeError("the HiSparse main pool does not cover exactly the sparse layers")
        k_shape, v_shape = self._kv_buffer_shapes()
        self.k_buffer = [factory.buffer("k", layer, k_shape[1:], self.store_dtype) for layer in factory.layers]
        self.v_buffer = [factory.buffer("v", layer, v_shape[1:], self.store_dtype) for layer in factory.layers]

    def pool_init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        a = bound.arguments
        if type(self) is not pool_cls or not a["enable_hisparse"] or a["main_pool_cls"] is not mha_cls:
            raise RuntimeError("elastic layers support the stock MiniMaxSparseKVPool with --enable-hisparse")
        eligible = tuple(layer for layer in a["sparse_layer_ids"] if a["start_layer"] <= layer < a["end_layer"])
        if not eligible or eligible != tuple(range(eligible[0], eligible[0] + len(eligible))):
            raise RuntimeError("the coordinator indexes sparse layers contiguously; this stage's are not")
        index_vmm = state["config"].features.get("index_vmm", False)
        if index_vmm:
            mi.validate_layout(a, eligible, memory_mod, torch)
        factory = Factory.tokens(state, torch, size=a["size"], ratio=a["host_to_device_ratio"],
                                 page=a["page_size"], layers=eligible)
        if index_vmm:
            a["index_k_pool_cls"] = mi.pool_class(memory_mod, factory, torch)
        state["factory"] = factory
        try:
            if index_vmm:
                originals["__init__"](*bound.args, **bound.kwargs)
            else:
                originals["__init__"](self, *args, **kwargs)
        finally:
            state.pop("factory")
        if index_vmm and (not factory.index_stock_bytes or self.index_kv_pool is not None or self.dense_pool is not None):
            raise RuntimeError("the native MiniMax pool did not construct the expected VMM index")
        state.update(memory=factory.memory, views=factory.views, eligible=eligible, pool=self,
                     physical_chunks=factory.seal(), stock_bytes=factory.stock_bytes,
                     index_stock_bytes=factory.index_stock_bytes)

    def getter(name, part):
        def hook(self, layer_id):
            if layer_id not in state.get("eligible", ()):
                return originals[name](self, layer_id)
            self._wait_for_layer(layer_id)
            k, v = _view(layer_id, "k"), _view(layer_id, "v")
            return dict(k=k, v=v, kv=(k, v))[part]
        return hook

    def set_kv_buffer(self, layer, loc, cache_k, cache_v, k_scale=None, v_scale=None):
        layer_id, main = layer.layer_id, self.main_pool
        if layer_id not in state.get("eligible", ()):
            return originals["set_kv_buffer"](self, layer, loc, cache_k, cache_v, k_scale, v_scale)
        raw, _, _ = memory_mod.unwrap_write_loc(loc)
        target = _store_target(layer_id, raw)
        if target is None:
            return originals["set_kv_buffer"](self, layer, loc, cache_k, cache_v, k_scale, v_scale)
        rows, view = target
        if {k_scale, v_scale} - {None, 1.0} or cache_k.dtype != main.dtype or main.store_dtype != main.dtype:
            raise RuntimeError("elastic layers store unscaled, unquantized K/V in the pool dtype only")
        k, v = state["views"][(layer_id, "k")][view], state["views"][(layer_id, "v")][view]
        memory_mod._set_kv_buffer_impl(cache_k, cache_v, k, v, rows, row_dim=main.row_dim,
                                       store_dtype=main.store_dtype, device_module=main.device_module,
                                       size_limit=k.shape[0], alt_stream=main.alt_stream, v_row_dim=main.v_row_dim)

    def set_fused_kv_index_buffer(self, layer, loc, cache_k, cache_v, cache_idx_k, cache_idx_v,
                                k_scale=None, v_scale=None, idx_k_scale=None, idx_v_scale=None):
        args = (layer, loc, cache_k, cache_v, cache_idx_k, cache_idx_v,
                k_scale, v_scale, idx_k_scale, idx_v_scale)
        if not _resident_fused_store(self, *args):
            return originals["set_fused_kv_index_buffer"](self, *args)

    hooks = dict(__init__=pool_init, get_key_buffer=getter("get_key_buffer", "k"),
                 get_value_buffer=getter("get_value_buffer", "v"), get_kv_buffer=getter("get_kv_buffer", "kv"),
                 set_kv_buffer=set_kv_buffer)
    if state["config"].features.get("resident_fused_store", False):
        hooks["set_fused_kv_index_buffer"] = set_fused_kv_index_buffer
    for name, hook in hooks.items():
        originals[name] = _patch(state, pool_cls, name, hook)
    originals["_create_buffers_normal"] = _patch(state, mha_cls, "_create_buffers_normal", create_buffers)


def _minimax_backend(state, torch):
    """Decode swap-in and sparse prefill of MiniMax-M3, installed when the coordinator binds."""
    backend_cls = importlib.import_module("sglang.srt.layers.attention.minimax_sparse_backend") \
        .MiniMaxSparseAttnBackend
    ops = importlib.import_module("sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse")

    def audit(self, forward_batch, topk_idx, layer_id):
        if os.environ.get("MM_SGL_MISS_AUDIT") != "1":
            return
        from benchmarks.minimax_sgl_miss_audit import GraphSnapshot
        c = self.hisparse_coordinator
        batch = topk_idx.shape[1]
        bank = state.setdefault("miss_audit_snapshots", {})
        if batch not in bank:
            bank[batch] = GraphSnapshot(layers=state["eligible"], batch_size=batch,
                                       topk_blocks=topk_idx.shape[2], hot_size=c.device_buffer_size,
                                       physical_hot_size=c.device_buffer_size,
                                       device=topk_idx.device)
        host_layer = layer_id - c.mem_pool_device.start_layer
        bank[batch].capture(layer_id, topk_idx[0], forward_batch.seq_lens,
                            forward_batch.req_pool_indices, c.req_device_buffer_tokens[host_layer])

    def swap_blocks(self, forward_batch, topk_idx, layer_id):
        rt = _runtime()
        if layer_id not in state["eligible"] or rt is None:
            return original_swap(self, forward_batch, topk_idx, layer_id)
        if rt.smooth_route(layer_id):
            kv = rt.kv
            masked, rows, reads = kv.smooth_select(kv.index[layer_id], forward_batch.req_pool_indices,
                                                   forward_batch.seq_lens, topk_idx[0], block=self.block_size_k)
            audit(self, forward_batch, masked[None], layer_id)
            swapped = original_swap(self, forward_batch, masked[None], layer_id)
            return kv.merge(swapped[0], rows, reads)[None]
        if rt.layer_mode(layer_id) == ekv.RESIDENT:
            return None             # the stock consumer reads req_to_token rows of the resident view
        audit(self, forward_batch, topk_idx, layer_id)
        return original_swap(self, forward_batch, topk_idx, layer_id)

    def forward_decode(self, *args, **kwargs):
        rt = _runtime()
        if rt is None or rt.mode != "smooth":
            return original_decode(self, *args, **kwargs)
        with rt.decode_context():
            return original_decode(self, *args, **kwargs)

    def prefill(*args, **kwargs):
        if len(args) < 3 or "loc_mapping" not in kwargs:
            raise RuntimeError(f"{PREFILL} expects the pinned positional K/V caches and loc_mapping keyword")
        if args[1].data_ptr() in state["resident_ptrs"]:
            kwargs["loc_mapping"] = None    # resident rows live at their logical locations
        elif kwargs["loc_mapping"] is None:
            raise RuntimeError("an offloaded prefill must read through the HiSparse location mapping")
        return original_prefill(*args, **kwargs)

    state["resident_ptrs"] = {v["resident"].data_ptr() for (_, part), v in state["views"].items() if part == "k"}
    original_swap = _patch(state, backend_cls, "_hisparse_swap_in_blocks", swap_blocks)
    original_decode = _patch(state, backend_cls, "forward_decode", forward_decode)
    original_prefill = _patch(state, ops, PREFILL, prefill)


# ---- DSA: GLM-5 / GLM-5.1 / GLM-5.2, DeepSeek-V3.2 ---------------------------------------------------------
def _dsa_pool(state, torch):
    """The HiSparse DSA pool's per-layer latent buffers get combined buffers; the indexer caches stay stock."""
    import inspect
    memory_mod = importlib.import_module("sglang.srt.mem_cache.memory_pool")
    pool_cls = importlib.import_module("sglang.srt.mem_cache.hisparse_memory_pool").HiSparseDSATokenToKVPool
    mla_cls, originals = memory_mod.MLATokenToKVPool, {}
    signature = inspect.signature(pool_cls.__init__)

    def create_buffers(self):
        factory = state.get("factory")
        if factory is None or not isinstance(self, pool_cls):
            return originals["_create_buffers"](self)
        if self.layer_num != len(factory.layers):
            raise RuntimeError("the HiSparse DSA pool does not cover exactly its stage's layers")
        self.kv_buffer = [factory.buffer("kv", layer, (1, self.kv_cache_dim), self.store_dtype)
                          for layer in factory.layers]

    def pool_init(self, *args, **kwargs):
        a = signature.bind(self, *args, **kwargs)
        a.apply_defaults()
        a = a.arguments
        if type(self) is not pool_cls or (a["start_layer"] or 0) != 0:
            raise RuntimeError("elastic layers support the stock HiSparseDSATokenToKVPool of one pipeline stage")
        if a["dtype"] != torch.bfloat16 or a["kv_cache_dim"] != a["kv_lora_rank"] + a["qk_rope_head_dim"]:
            raise RuntimeError("elastic DSA layers need an unquantized BF16 latent cache (--kv-cache-dtype bfloat16)")
        layers = tuple(range(a["layer_num"]))
        state["factory"] = Factory.tokens(state, torch, size=a["size"], ratio=a["host_to_device_ratio"],
                                          page=a["page_size"], layers=layers)
        try:
            originals["__init__"](self, *args, **kwargs)
        finally:
            factory = state.pop("factory")
        state.update(memory=factory.memory, views=factory.views, eligible=layers, pool=self,
                     physical_chunks=factory.seal(), stock_bytes=factory.stock_bytes)

    def getter(name):
        def hook(self, layer_id):
            if self is not state.get("pool"):
                return originals[name](self, layer_id)
            if self.layer_transfer_counter is not None:
                self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
            kv = _view(layer_id, "kv")
            return kv if name == "get_key_buffer" else kv[..., :self.kv_lora_rank]
        return hook

    def set_mla_kv_buffer(self, layer, loc_info, cache_k_nope, cache_k_rope):
        raw, _, _ = memory_mod.unwrap_write_loc(loc_info)
        target = _store_target(layer.layer_id, raw)
        if target is None:
            return originals["set_mla_kv_buffer"](self, layer, loc_info, cache_k_nope, cache_k_rope)
        rows, view = target
        mla_cls._write_mla_kv_buffer(self, state["views"][(layer.layer_id, "kv")][view], rows, cache_k_nope,
                                     cache_k_rope)

    def translate(self, compressed_indices):
        """Prefill page tables: a resident layer's rows are its logical locations."""
        rt = _runtime()
        if rt is not None and rt.layer is not None and rt.layer_mode(rt.layer) == ekv.RESIDENT:
            return compressed_indices
        return originals["translate_loc_to_hisparse_device"](self, compressed_indices)

    for owner, name, hook in ((pool_cls, "__init__", pool_init), (pool_cls, "set_mla_kv_buffer", set_mla_kv_buffer),
                              (pool_cls, "translate_loc_to_hisparse_device", translate),
                              (mla_cls, "_create_buffers", create_buffers),
                              (mla_cls, "get_key_buffer", getter("get_key_buffer")),
                              (mla_cls, "get_value_buffer", getter("get_value_buffer"))):
        originals[name] = _patch(state, owner, name, hook)


def _dsa_backend(state, torch):
    """Layer context of every DSA attention call (location translation has no layer argument), and the smooth
    decode context; installed when the coordinator binds."""
    backend_cls = importlib.import_module("sglang.srt.layers.attention.dsa_backend").DeepseekSparseAttnBackend
    originals = {}

    def wrap(name, decode):
        def hook(self, *args, **kwargs):
            rt = _runtime()
            if rt is None:
                return originals[name](self, *args, **kwargs)
            layer = args[3] if len(args) > 3 else kwargs["layer"]
            with rt.layer_context(layer.layer_id), \
                    (rt.decode_context() if decode and rt.mode == "smooth" else nullcontext()):
                return originals[name](self, *args, **kwargs)
        return hook

    for name, decode in (("forward_extend", False), ("forward_decode", True)):
        originals[name] = _patch(state, backend_cls, name, wrap(name, decode))


# ---- DeepSeek-V4-Flash: C4 layers --------------------------------------------------------------------------
def _dsv4_pool(state, torch):
    """The HiSparse C4 pool's per-layer page buffers get combined buffers (a C4 page of 64 records is one row,
    covering 256 logical tokens); SWA, C128, indexer and compressor-state pools stay stock."""
    module = importlib.import_module("sglang.srt.mem_cache.deepseek_v4_memory_pool")
    token_pool_cls, single_cls, c4_cls = (module.DeepSeekV4TokenToKVPool, module.DeepSeekV4SingleKVPool,
                                          module.HiSparseC4DevicePool)
    records = ekv.C4Layers.PAGE
    originals = {}

    def make_kv_pool(self, **kwargs):
        if kwargs.get("cls") is not c4_cls:
            return originals["_make_kv_pool"](self, **kwargs)
        if self._unified_kv or self.uniform_fp8:
            raise RuntimeError("elastic C4 layers need the paged V4 layout (no unified KV, no trtllm uniform FP8)")
        layers = tuple(i for i in range(self._stage_start, self._stage_end) if self.compression_ratios[i] == 4)
        page = kwargs["global_page_size"]
        if len(layers) != kwargs["layer_num"] or kwargs["page_size"] != records or page != 4 * records:
            raise RuntimeError("the pinned pool built its C4 HiSparse pool differently than expected")
        stock_pages = module._num_dsv4_physical_kv_pages(kwargs["size"], records, page)
        factory = Factory(state, torch, max_tokens=self.c4_logical_size * 4 // page * page,
                          hot_rows=(stock_pages - 1) * records, page_tokens=page, layers=layers,
                          chunk_bytes=state["chunk_bytes"])
        factory.stock_pages, state["factory"] = stock_pages, factory
        try:
            pool = originals["_make_kv_pool"](self, **kwargs)
        finally:
            state.pop("factory")
        if factory.made != len(layers):
            raise RuntimeError("the C4 pool did not build its buffers through create_buffer")
        state.update(memory=factory.memory, views=factory.views, eligible=layers, pool=pool,
                     physical_chunks=factory.seal(), stock_bytes=factory.stock_bytes)
        return pool

    def create_buffer(self, *, num_pages):
        factory = state.get("factory")
        if factory is None or not isinstance(self, c4_cls):
            return originals["create_buffer"](self, num_pages=num_pages)
        originals["create_buffer"](self, num_pages=0)     # sets kv_cache_total_dim and bytes_per_page_padded
        if num_pages != factory.stock_pages:
            raise RuntimeError("the C4 pool sized its pages differently than expected")
        return factory.buffer("c4", factory.layers[factory.made], (self.bytes_per_page_padded,), self.store_dtype,
                              stock_rows=num_pages, pad_rows=1, tokens_per_row=4 * records, locs_per_row=records)

    def get_key_buffer(self, layer_id):
        if self is not state.get("pool"):
            return originals["get_key_buffer"](self, layer_id)
        view = _view(state["eligible"][layer_id], "c4")
        return view.view(self.dtype) if self.store_dtype != self.dtype else view

    def translate(name):
        def hook(self, compressed_indices):
            """Inside a C4 layer's forward: resident rows are the records, smooth decode stores use route rows;
            elsewhere (allocator, staging) the stock mapping."""
            rt = _runtime()
            layer = None if rt is None else rt.layer
            if self is not state.get("pool") or layer not in state.get("eligible", ()):
                return originals[name](self, compressed_indices)
            if rt.mode == "smooth" and rt.decoding and layer in rt.cfg.managed:
                rows = rt.kv.store_rows(rt.kv.index[layer], compressed_indices)
            elif rt.layer_mode(layer) == ekv.RESIDENT:
                rows = compressed_indices
            else:
                return originals[name](self, compressed_indices)
            return rows.to(torch.int32) if name == "translate_loc_to_hisparse_device" else rows
        return hook

    def store(name):
        def hook(self, layer_id, loc, *args, **kwargs):
            if self is not state.get("pool"):
                return originals[name](self, layer_id, loc, *args, **kwargs)
            layer = state["eligible"][layer_id]
            target = _store_target(layer, loc)
            if target is None:
                return originals[name](self, layer_id, loc, *args, **kwargs)
            rows, view = target
            saved, self.kv_buffer[layer_id] = self.kv_buffer[layer_id], state["views"][(layer, "c4")][view]
            try:
                return getattr(single_cls, name)(self, layer_id, rows, *args, **kwargs)
            finally:
                self.kv_buffer[layer_id] = saved
        return hook

    for owner, name, hook in ((token_pool_cls, "_make_kv_pool", make_kv_pool),
                              (single_cls, "create_buffer", create_buffer),
                              (single_cls, "get_key_buffer", get_key_buffer),
                              *((c4_cls, name, translate(name)) for name in ("translate_loc_to_hisparse_device",
                                                                              "_translate_loc_to_hisparse_device")),
                              *((c4_cls, name, store(name)) for name in ("set_key_buffer", "set_key_buffer_fused"))):
        originals[name] = _patch(state, owner, name, hook)


def _dsv4_backend(state, torch):
    """Layer context of every C4 layer's forward (compressor stores, indexer page tables and swap-in all run
    inside it; none of them carries the model layer), plus the smooth decode context; installed at bind."""
    layer_cls = importlib.import_module("sglang.srt.models.deepseek_v4").MQALayer

    def forward(self, x, positions, forward_batch, *args, **kwargs):
        rt = _runtime()
        if rt is None or self.layer_id not in state["eligible"]:
            return original(self, x, positions, forward_batch, *args, **kwargs)
        decode = rt.mode == "smooth" and forward_batch.forward_mode.is_decode()
        with rt.layer_context(self.layer_id), (rt.decode_context() if decode else nullcontext()):
            return original(self, x, positions, forward_batch, *args, **kwargs)

    original = _patch(state, layer_cls, "forward", forward)


ANCHOR_COPY_BLOCKS = 32     # grid of a smooth anchor's own planned copy (on the critical path, unlike followers')


def _planned_copy(module, c, kv, i, num_reqs, blocks):
    """Replay the anchor's miss plan into pool layer i only while i is offloaded: the request count the kernel
    reads is ``num_real_reqs`` gated by the route table on the device, so one captured graph serves both modes."""
    gate = kv.gate(i, c.num_real_reqs)
    module.copy_cache_planned_mla(miss_src=c._miss_src[:num_reqs], miss_dst=c._miss_dst[:num_reqs],
                                  miss_count=c._miss_count[:num_reqs], num_real_reqs=gate,
                                  host_cache=c.mem_pool_host.kv_buffer[i], device_buffer=c.mem_pool_device.kv_buffer[i],
                                  item_size_bytes=c.item_size_bytes, num_blocks=blocks,
                                  is_dsv4_layout=c.is_dsv4_hisparse, skip_io=c.skip_io)


def _swap_coordinator(state, torch, module):
    """Page-selection swap-in (DSA, DeepSeek-V4 C4) by layer mode. ``layer_id`` is the pool index: the model layer
    for DSA (one stage, start 0), the C4 pool index for DeepSeek-V4, whose indexer passes every argument by
    keyword (hence the stock parameter names). Steady: a resident layer reads its logical rows; a resident anchor
    whose shared-index followers are offloaded still runs its kernel with ``skip_io`` (slot table and miss plan,
    no bytes of its own). Smooth: masked selection plus merge, except anchors and followers of shared-index
    groups, which keep the full plan and gate their bytes on the route table (``_planned_copy``)."""
    cls, originals = module.HiSparseCoordinator, {}

    def smooth(rt, i):
        return rt.mode == "smooth" and rt.decoding and rt.kv.layers[i] in rt.cfg.managed

    def resident(rt, i):
        return rt.layer_mode(rt.kv.layers[i]) == ekv.RESIDENT

    def group_of(c, i):
        return c._prefetch_groups.get(i) if c.enable_prefetch else None

    def follower(c, i):
        return c.enable_prefetch and c._is_shared_index_layer[i]

    def swap_pages(self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id):
        rt = _runtime()
        stock = originals["swap_in_selected_pages"]
        seq_lens, top_k = compressed_seq_lens, top_k_result
        if rt is None or top_k.ndim != 2:
            return stock(self, req_pool_indices, seq_lens, top_k, layer_id)
        kv, i = rt.kv, layer_id
        group = group_of(self, i)
        if smooth(rt, i):
            if group or follower(self, i):
                hot = stock(self, req_pool_indices, seq_lens, top_k, layer_id)
                if group:
                    _planned_copy(module, self, kv, i, req_pool_indices.size(0), ANCHOR_COPY_BLOCKS)
                _, rows, reads = kv.smooth_select(i, req_pool_indices, seq_lens, top_k)
            else:
                masked, rows, reads = kv.smooth_select(i, req_pool_indices, seq_lens, top_k)
                hot = stock(self, req_pool_indices, seq_lens, masked, layer_id)
            return kv.merge(hot, rows, reads)
        if not resident(rt, i):
            return stock(self, req_pool_indices, seq_lens, top_k, layer_id)
        # A smooth graph is captured once, so a pinned anchor of switchable followers always plans for them.
        feeds = group and any(kv.layers[f] in rt.cfg.managed if rt.mode == "smooth" and rt.decoding
                              else not resident(rt, f) for f in group)
        if feeds:
            stock(self, req_pool_indices, seq_lens, top_k, layer_id)
        return kv.resident_page_table(req_pool_indices, top_k, seq_lens)

    def run_swap(self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id, record_plan=False):
        rt = _runtime()
        stock = originals["_run_swap_in_kernel"]
        if rt is None:
            return stock(self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id, record_plan)
        quiet = bool(group_of(self, layer_id)) if smooth(rt, layer_id) else resident(rt, layer_id)
        saved, self.skip_io = self.skip_io, self.skip_io or quiet
        try:
            return stock(self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id, record_plan)
        finally:
            self.skip_io = saved

    def copy_only(self, num_reqs, skip_layer):
        rt = _runtime()
        if rt is not None and smooth(rt, skip_layer):
            return _planned_copy(module, self, rt.kv, skip_layer, num_reqs, self._prefetch_copy_blocks)
        if rt is not None and resident(rt, skip_layer):
            return None             # a resident follower reads its own logical rows
        return originals["_run_copy_only_kernel"](self, num_reqs, skip_layer)

    for name, hook in (("swap_in_selected_pages", swap_pages), ("_run_swap_in_kernel", run_swap),
                       ("_run_copy_only_kernel", copy_only)):
        originals[name] = _patch(state, cls, name, hook)


# ---- HiSparse coordinator: write-through, staging, admission ------------------------------------------------
def _coordinator(state, torch, dist):
    module = importlib.import_module("sglang.srt.managers.hisparse_coordinator")
    cls, device_module, originals = module.HiSparseCoordinator, module.device_module, {}

    def init(self, *args, **kwargs):
        originals["__init__"](self, *args, **kwargs)
        _bind(state, self, torch=torch, dist=dist, module=module)

    def eager_backup(self, seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu):
        """The stock previous-token backup, from the rows each layer's last forward wrote (write-through)."""
        rt = _runtime()
        if rt is None:
            return originals["_eager_backup_previous_token"](self, seq_lens, req_pool_indices, seq_lens_cpu,
                                                             req_pool_indices_cpu)
        r, slots, records = self.compress_ratio, [], []
        seqs, req_slots = seq_lens_cpu.tolist(), req_pool_indices_cpu.tolist()
        for seq, rid in zip(seqs, req_slots):
            if self._skip_first_backup[rid]:
                self._skip_first_backup[rid] = False
            elif (seq - 1) % r == 0:      # the previous step produced record (seq - 1) // r - 1
                slots.append(rid)
                records.append((seq - 1) // r - 1)
        kv = rt.kv
        if slots and not (
            (rt.cfg.feature("skip_empty_host_writeback") and kv.try_reserve_without_writeback(slots, records))
            or (rt.cfg.feature("allocated_host_writeback")
                and kv.try_allocated_writeback(slots, records, req_slots, seqs, seq_lens, req_pool_indices))
        ):
            host = torch.cat([self.mem_pool_host.alloc_paged_token_slots(
                self.req_to_host_pool, self.req_to_host_pool_allocated_len, rid, record, 1)
                for rid, record in zip(slots, records)])
            kv.write_through(slots, records, host)
        kv.forward_begins()
        kv.decode_begins(req_slots, [seq // r for seq in seqs])

    def admit_request_into_staging(self, req):
        rt = _runtime()
        if rt is None:
            return originals["admit_request_into_staging"](self, req)
        req.hisparse_staging = True
        slot = req.kv.req_pool_idx
        full = self.req_to_token_pool.req_to_token[slot, :req.extend_end].to(dtype=torch.int64, copy=True)
        hot = self.mem_pool_device.translate_loc_from_full_to_hisparse_device(full)
        host = self.mem_pool_host.alloc_paged_token_slots(self.req_to_host_pool, self.req_to_host_pool_allocated_len,
                                                          slot, 0, len(hot))
        start, finish = device_module.Event(), device_module.Event()
        start.record()
        with device_module.stream(self.write_staging_stream):
            start.wait(self.write_staging_stream)
            rt.kv.stage(slot, host, hot)
            finish.record()
            for tensor in (host, hot):
                if tensor.is_cuda:
                    tensor.record_stream(self.write_staging_stream)
        self.ack_staging_queue.append(module.HiSparseAct(start, finish, req))

    def alloc_device_buffer(self, req):
        originals["alloc_device_buffer"](self, req)
        rt = _runtime()
        if rt is not None:          # staged prompts are complete in host; direct ones arrived there
            staged = getattr(req, "hisparse_staging", False)
            rt.kv.admitted(req.kv.req_pool_idx,
                           self.host_token_len(req.extend_end if staged else req.kv.kv_allocated_len))

    def admit_request_direct(self, req):
        """PD decode: stock admission (offloaded layers start all-miss, or preloaded when short), then the
        resident layers' logical rows are filled from host on the staging stream."""
        originals["admit_request_direct"](self, req)
        rt = _runtime()
        if rt is not None:
            slot, n = req.kv.req_pool_idx, self.host_token_len(req.kv.kv_allocated_len)
            quota = rt.cfg.resident_ingress_block_quota if rt.cfg.model == "minimax_m3" else 2
            rt.kv.fill_request(slot, n, self.req_to_host_pool[slot, :n],
                               stream=self.write_staging_stream if torch.cuda.is_available() else None,
                               req=req, block_quota=quota)

    def preload(self, req):
        rt = _runtime()
        if rt is None:
            return originals["_preload_to_device_buffer"](self, req)
        slot, n = req.kv.req_pool_idx, self.host_token_len(req.kv.kv_allocated_len)
        rt.kv.preload(self.req_to_host_pool[slot, :n], self.req_to_device_buffer[slot, :n])

    def request_finished(self, req):
        rt = _runtime()
        if rt is not None:
            for event, held in [f for f in rt.kv.fills if f[1] is req]:
                event.synchronize()     # the fill writes rows this release hands back
                rt.kv.fills.remove((event, held))
        originals["request_finished"](self, req)
        if rt is not None:
            rt.kv.finished(req.kv.req_pool_idx)

    hooks = dict(__init__=init, _eager_backup_previous_token=eager_backup,
                 admit_request_into_staging=admit_request_into_staging, alloc_device_buffer=alloc_device_buffer,
                 admit_request_direct=admit_request_direct, _preload_to_device_buffer=preload,
                 request_finished=request_finished)
    for name, hook in hooks.items():
        originals[name] = _patch(state, cls, name, hook)
    return module


def _context_errors(*, index_vmm=False, file_handoff=None):
    """Execution the elastic path is built for: single-stream decode, eager prefill, no speculation."""
    context = importlib.import_module("sglang.srt.runtime_context")
    errors = []
    schedule, execution, memory = context.get_schedule(), context.get_exec(), context.get_memory()
    disagg = context.get_disagg()
    if (index_vmm and disagg.disaggregation_mode != "null"
            and (file_handoff not in mi.FILE_HANDOFFS
                 or disagg.disaggregation_transfer_backend != "fake")):
        errors.append("MiniMax index_vmm requires local execution or the pinned file handoff without live registration")
    if ((not schedule.disable_overlap_schedule and disagg.disaggregation_mode != "decode")
            or execution.overlap.enable_two_batch_overlap
            or execution.overlap.enable_single_batch_overlap or not memory.disable_radix_cache
            or context.get_spec().speculative_algorithm not in (None, "NONE")
            or disagg.disaggregation_mode not in ("null", "decode") or disagg.enable_pdmux
            or context.get_parallel().pp_size != 1):
        errors.append("scheduler overlap requires a PD decode worker; no two-batch overlap, Radix, speculation, prefill-side "
                      "disaggregation, PD multiplexing or PP")
    graph = execution.graph.cuda_graph_config
    if graph.decode.backend not in ("disabled", "full"):
        errors.append("decode must be eager or full CUDA Graph")
    if graph.prefill.backend != "disabled":
        errors.append("prefill must run eagerly: its stores follow the layer modes of the moment")
    return errors


def _model_errors(state, c, cfg):
    pool, errors = state.get("pool"), []
    if pool is None:
        return ["the HiSparse pool was built before install(); start a fresh worker"]
    if cfg.model == "minimax_m3" and (not c.is_m3_hisparse or c.mem_pool_device is not pool.main_pool):
        errors.append("the MiniMax binding needs the M3 HiSparse coordinator over the elastic main pool")
    if cfg.model == "dsa" and (c.is_m3_hisparse or c.is_dsv4_hisparse or c.mem_pool_device is not pool):
        errors.append("the DSA binding needs the HiSparse DSA coordinator over the elastic pool")
    if cfg.model == "deepseek_v4" and (not c.is_dsv4_hisparse or c.mem_pool_device is not pool
                                       or c.compress_ratio != 4):
        errors.append("the DeepSeek-V4 binding needs the C4 HiSparse coordinator over the elastic C4 pool")
    if c.spec_swap.enabled or c.skip_io:
        errors.append("speculative decoding and the skip-IO probe are unsupported")
    if c.req_device_buffer_tokens.shape[0] != len(state["eligible"]):
        errors.append("swap tables must cover exactly the elastic layers")
    if cfg.feature("compaction") and cfg.model == "minimax_m3":
        subs = [p for p in (pool.dense_pool, pool.index_kv_pool, pool.index_k_pool) if p is not None]
        if any(getattr(p, "kv_cache_layout", "nhd") != "nhd" for p in subs):
            errors.append("compaction moves token rows of the dense and index pools; they must be NHD")
    if cfg.feature("compaction") and cfg.model == "dsa" and getattr(pool, "index_kpool", 1) != 1:
        errors.append("compaction relocates indexer keys per token, which needs index_kpool == 1")
    return errors


def _movers(state, cfg):
    """Relocate logical-location dense/index rows before compaction releases backing."""
    pool = state["pool"]
    if cfg.model == "dsa":
        return [pool.index_key_cache.move]
    tensors = [t for p in (pool.dense_pool, pool.index_kv_pool, pool.index_k_pool) if p is not None
               for t in (*p.k_buffer, *getattr(p, "v_buffer", []))]

    def move(dst, src):
        for tensor in tensors:
            tensor[dst] = tensor[src]
    return [move]

def _bind(state, c, *, torch, dist, module):
    """Gate, config resolution, TP agreement and the Runtime of one coordinator; runs before any request."""
    if state.get("runtime") is not None:
        raise RuntimeError("one HiSparse coordinator per worker process")
    cfg = state["config"]
    errors = _context_errors(index_vmm=cfg.features.get("index_vmm", False),
                             file_handoff=state.get("file_handoff")) + _model_errors(state, c, cfg)
    if errors:
        raise RuntimeError("elastic HiSparse incompatible: " + "; ".join(errors))
    eligible = state["eligible"]
    followers = [layer for i, layer in enumerate(eligible) if c.enable_prefetch and c._is_shared_index_layer[i]]
    cost = ep.CostModel(ep.load_profile(cfg, REPO_ROOT))
    bound = cfg.resolve(eligible, followers=followers,
                        miss_rate=cost.ranking_rate)
    # Resolve symbolic managed groups before choosing which combined pointers
    # need a mapped base. Do this before Runtime builds its capacity cache/maps.
    state["memory"].configure_base_anchors(bound.managed if bound.mode == "smooth" else ())
    owner = {skip: anchor for anchor, skips in c._prefetch_groups.items() for skip in skips} \
        if c.enable_prefetch else {}
    views = state["views"]
    parts = dict(minimax_m3=("k", "v"), dsa=("kv",), deepseek_v4=("c4",))[cfg.model]
    offsets = [views[(layer, parts[0])]["hot_offset"] for layer in eligible]
    if any(views[(layer, part)]["hot_offset"] != offsets[i] for i, layer in enumerate(eligible) for part in parts):
        raise RuntimeError("K and V rows of a layer differ in size; one hot offset per layer is required")
    signature = dict(model=cfg.model, eligible=list(eligible), managed=list(bound.managed), offsets=offsets,
                     chunks=state["physical_chunks"], config=bound.digest,
                     base_anchor_layers=sorted(state["memory"].layout.base_anchor_layers))
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    hashes = [None] * c.tp_world_size
    dist.all_gather_object(hashes, identity, group=c.tp_group)
    if hashes != [identity] * c.tp_world_size:
        raise RuntimeError("TP ranks disagree on the elastic layers or the chunk pool")

    def make_kv(rt):
        full = [views[(layer, parts[0])]["full"] for layer in eligible]
        if cfg.model == "minimax_m3":
            rows = ekv.MHALayers(torch, full, [views[(layer, "v")]["full"] for layer in eligible], c.mem_pool_host,
                                 batched_writeback=bound.feature("batched_writeback"))
        else:
            rows = (ekv.MLALayers if cfg.model == "dsa" else ekv.C4Layers)(torch, full, c.mem_pool_host)
        return ekv.ElasticKV(rows, c, layers=eligible, managed=bound.managed, hot_offset=offsets,
                             offloaded=bound.offloaded(rt.level), torch=torch, device=torch.device(c.device),
                             ratio=c.compress_ratio, owner=owner, through=bound.feature("write_through"),
                             mapping=c.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping)

    def compaction_buffers(rt):
        inactive = set(rt.cfg.offloaded(rt.level)) - set(rt._filling())
        return ([(v["full"], v["hot_offset"]) for (layer, _), v in views.items() if layer not in inactive],
                _movers(state, cfg))

    state.update(config=bound, max_running=c.req_to_token_pool.req_to_token.shape[0] - 1, make_kv=make_kv,
                 compaction_buffers=compaction_buffers, repo_root=REPO_ROOT, signature=signature)
    state["runtime"] = rt = Runtime(state, c, torch=torch, dist=dist)
    # The route kernels serve smooth selection, merge and stores, and the resident page tables of DSA and C4.
    if bound.feature("fused_route") and torch.cuda.is_available() and (bound.mode == "smooth"
                                                                       or cfg.model != "minimax_m3"):
        from . import elastic_route
        checks = [elastic_route.self_check(torch, rt.kv.device, ratio=c.compress_ratio)]
        if cfg.model == "minimax_m3":
            checks.append(elastic_route.self_check(torch, rt.kv.device, block=128))
        if not all(checks):
            raise RuntimeError("the CUDA route kernels disagree with their torch statements on this device; "
                               "set features.fused_route to false")
        rt.kv.fused = elastic_route
    dict(minimax_m3=_minimax_backend, dsa=_dsa_backend, deepseek_v4=_dsv4_backend)[cfg.model](state, torch)
    emit(_bound_receipt(state, c, rt), rt.rank)


def _bound_receipt(state, c, rt):
    cfg, layout = rt.cfg, rt.memory.layout
    return dict(event="hisparse_elastic_bound", tp_size=c.tp_world_size, model=cfg.model, mode=cfg.mode,
                config_file_sha256=state["digest"], config_sha256=cfg.digest, resolved_config=cfg.as_dict(),
                chunk_bytes=layout.chunk, physical_chunks=state["physical_chunks"], stock_bytes=state["stock_bytes"],
                index_stock_bytes=state.get("index_stock_bytes", 0),
                physical_pool_scope="main_and_index" if cfg.features.get("index_vmm", False) else "main_only",
                base_anchor_layers=sorted(layout.base_anchor_layers),
                base_anchor_bytes=sum(layout.chunk for s in layout.specs
                                      if s.kind == em.SWITCHABLE and s.layer in layout.base_anchor_layers),
                levels=ep.describe_levels(cfg, rt.controller.geometry, rt.hot.tokens()),
                start=dict(level=rt.level, tokens=rt.logical.tokens(), hot_rows=rt.hot.tokens()),
                signature=state["signature"], pending_hardware=list(PENDING_HARDWARE))


# ---- scheduler, graphs and the operator pin ----------------------------------------------------------------
def _native_scheduler_wrapper(owner, name, metrics):
    """Match the pinned stage wrapper and its optional native NVTX wrapper, including their targets."""
    import inspect
    current = owner.__dict__.get(name)
    original = getattr(current, "__wrapped__", None)
    code = getattr(original, "__code__", None)
    if (code is None or hasattr(original, "__wrapped__") or original.__module__ != owner.__module__
            or getattr(code, "co_qualname", original.__qualname__) != f"{owner.__qualname__}.{name}"
            or Path(code.co_filename).resolve() != Path(inspect.getfile(owner)).resolve()):
        return None
    expected = metrics.scheduler_stage_method(metrics.SCHEDULER_STAGE_GET_NEXT_BATCH)(original)
    if current.__code__ is not expected.__code__ or current.__globals__ is not expected.__globals__:
        return None
    actual = inspect.getclosurevars(current).nonlocals
    wanted = inspect.getclosurevars(expected).nonlocals
    target, native = actual["profiled_func"], wanted["profiled_func"]
    if actual["stage"] != wanted["stage"]:
        return None
    if target is native:
        return current
    if (getattr(target, "__code__", None) is getattr(native, "__code__", None)
            and getattr(target, "__globals__", None) is native.__globals__
            and getattr(target, "__wrapped__", None) is original
            and inspect.getclosurevars(target).nonlocals == inspect.getclosurevars(native).nonlocals):
        return current
    return None


def _scheduler(state):
    """The controller ticks between batches, on every TP rank, in both the normal and the PD decode loop."""
    scheduler_cls = importlib.import_module("sglang.srt.managers.scheduler").Scheduler
    mixin = importlib.import_module("sglang.srt.disaggregation.decode").SchedulerDisaggregationDecodeMixin

    def next_batch(self, running_batch, last_batch):
        rt = _runtime()
        if rt is not None:
            rt.tick(self, last_batch)
        return original_next(self, running_batch, last_batch)

    def next_disagg_batch(self, running_batch):
        rt = _runtime()
        if rt is not None:
            rt.tick(self)
        return original_disagg(self, running_batch)

    metrics = importlib.import_module("sglang.srt.observability.scheduler_stage_metrics")
    original_next = _patch(state, scheduler_cls, "get_next_batch_to_run", next_batch,
                           native_wrapper=_native_scheduler_wrapper(scheduler_cls, "get_next_batch_to_run", metrics))
    original_disagg = _patch(state, mixin, "get_next_disagg_decode_batch_to_run", next_disagg_batch,
                             native_wrapper=_native_scheduler_wrapper(mixin, "get_next_disagg_decode_batch_to_run", metrics))


def _graphs(state):
    """Steady mode keys the decode runner's graphs by level and captures every precapture level at start-up."""
    runner_cls = importlib.import_module("sglang.srt.model_executor.runner.decode_cuda_graph_runner") \
        .DecodeCudaGraphRunner
    backend_cls = importlib.import_module("sglang.srt.model_executor.runner_backend.full_cuda_graph_backend") \
        .FullCudaGraphBackend
    originals = {}

    def capture(self):
        rt = _runtime()
        if rt is None or getattr(self.model_runner, "is_draft_worker", False):
            return originals["capture"](self)
        state["graph_runner"], state["stock_capture"] = self, originals["capture"]
        if rt.has_resident_fastpath():
            return rt.precapture_smooth(self)
        if rt.mode != "steady":
            return originals["capture"](self)
        return rt.precapture(self)

    def key(backend, shape_key):
        rt = _runtime()
        mine = rt is not None and backend._cuda_graph_runner is state.get("graph_runner")
        return rt.graph_key(shape_key) if mine else shape_key

    def capture_one(self, shape_key, forward_fn, *args, **kwargs):
        return originals["capture_one"](self, key(self, shape_key), forward_fn, *args, **kwargs)

    def can_run(self, forward_batch, shape_key):
        return originals["can_run"](self, forward_batch, key(self, shape_key))

    def replay(self, shape_key, static_forward_batch, **kwargs):
        return originals["replay"](self, key(self, shape_key), static_forward_batch, **kwargs)

    originals["capture"] = _patch(state, runner_cls, "capture", capture)
    for name, hook in (("capture_one", capture_one), ("can_run", can_run), ("replay", replay)):
        originals[name] = _patch(state, backend_cls, name, hook)

def _trigger(state):
    """``hisparse_elastic_level`` in POST /set_internal_state pins every TP rank to a level (null: controller)."""
    module = importlib.import_module("sglang.srt.managers.scheduler_components.internal_state")
    controller_cls = module.SchedulerInternalStateController

    def validate(key, value):
        rt = _runtime()
        if rt is None:
            raise module.UpdateRejected(f"{key} needs a worker bound to elastic HiSparse")
        if value is not None and (type(value) is not int or not 0 <= value <= rt.cfg.max_level):
            raise module.UpdateRejected(f"{key} must be null (controller) or a level 0..{rt.cfg.max_level}")

    def apply(key, value):
        rt = _runtime()
        rt.pinned_level = value
        emit(dict(event="hisparse_elastic_pin", level=value, step=rt.steps), rt.rank)

    def update_handlers(self):
        handlers = original(self)
        handlers[LEVEL_KEY] = module._UpdateHandler(validate, apply)
        return handlers

    original = _patch(state, controller_cls, "_update_handlers", update_handlers)


# ---- install ------------------------------------------------------------------------------------------------
def elastic_digests():
    """Pinned SGLang inputs of this adapter: the issue #11 manifest plus ``elastic_dependency_sha256``."""
    return {**pinned_digests(), **json.loads(PROVENANCE.read_text())["elastic_dependency_sha256"]}


_FILE_RECEIVERS = {
    "1": {
        "decode.py": "f1a3989f29b3e28501a05f93fda66008597f89f20ec547d0b122b3dab3237fc2",
        "file_handoff.py": "f1f92539e4eabe379167251ce14484d50fc125a81f8f5b1e5538f1688800c204",
    },
    "b8": {
        "decode.py": "6c6f6059076db1d8533c3f2e4f69b1fd1c798a1f71ca8ba976e5880aa8a05d9c",
        "file_handoff.py": "14f72e2919b575ec24e944883a044782b735a26dc58bc16087811355f6275749",
        "import_wave.py": "783fc8a839df010e8d5d53d358a3fc8f0b0fea6426180eba24bab0c845f74353",
        "import_replay.py": "84e5e96e9d76c35d75462c4f4ad61634869bf19c10436ad2e07be72bd0fbdaa2",
    },
}


_FILE_RECEIVERS["b8-overlap"] = dict(_FILE_RECEIVERS["b8"], **{
    "import_wave.py": "620f532d83a967296e347f12b81959c7112a30043f1758d6d1ac0495f799af32",
})
_FILE_RECEIVERS["b8-overlap-tp8"] = dict(_FILE_RECEIVERS["b8-overlap"], **{
    "file_handoff.py": "a72b5337e5dcc53c139186490a1b01ebdf15ff7e614b03641594eb9dae4336f1",
})
_FILE_RECEIVERS["b8-overlap-tp4"] = dict(_FILE_RECEIVERS["b8-overlap"], **{
    "file_handoff.py": "b87d73aaaed6e089fcd3e2d6b149c744771338df7d52a80200f6d438b925f3f2",
    "import_wave.py": "782fda3dcc9acc01723958957cab738f33eee40f54ea246b674c9f5e2c9b8347",
})


MINIMAX_PADDING_SOURCE = "kernels/ops/attention/minimax_sparse/decode/topk_sparse.py"
MINIMAX_PADDING_SHA = "e6cdcd9e06b810f75f09f968289a6b76d6a44dea08e3125cd5af0862339b5b20"


def verify_digests(root, *, file_handoff=None, minimax_padding_safety=None):
    expected_files = elastic_digests()
    if minimax_padding_safety is not None:
        if minimax_padding_safety != "v1":
            raise ValueError(f"unknown MiniMax padding safety overlay {minimax_padding_safety!r}")
        expected_files[MINIMAX_PADDING_SOURCE] = MINIMAX_PADDING_SHA
    if file_handoff is not None:
        if file_handoff not in _FILE_RECEIVERS:
            raise ValueError(f"unknown MiniMax file receiver {file_handoff!r}")
        expected_files.update({
            f"srt/disaggregation/{name}": digest for name, digest in _FILE_RECEIVERS[file_handoff].items()
        })
    return {rel: ("missing" if not (Path(root) / rel).is_file() else
                  "ok" if hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() == expected else "mismatch")
            for rel, expected in sorted(expected_files.items())}


def _guard_index_file_restore(state):
    module = importlib.import_module("sglang.srt.disaggregation.file_handoff")

    def restore(root, m, rank, ids, hpool, ipool, hrows, irows):
        mi.validate_import_rows(state["runtime"], irows)
        return original(root, m, rank, ids, hpool, ipool, hrows, irows)

    original = _patch(state, module, "restore", restore)


def install(config, config_sha256):
    """Patch the pinned symbols in this worker before the KV pools, coordinator and backends exist. A process
    keeps one frozen configuration; a different one needs a new process."""
    global _STATE
    if _STATE is not None:
        if _STATE["digest"] != config_sha256:
            raise RuntimeError("the elastic configuration is frozen for this worker")
        return True
    import torch
    import torch.distributed as dist
    import sglang
    file_handoff = os.environ.get("HISPARSE_MINIMAX_FILE_HANDOFF")
    padding_safety = os.environ.get("HISPARSE_MINIMAX_PADDING_SAFETY")
    index_vmm = config.features.get("index_vmm", False)
    if index_vmm and file_handoff is not None and file_handoff not in mi.FILE_HANDOFFS:
        raise ValueError("MiniMax index_vmm requires a pinned overlap TP4/TP8 file handoff")
    if (file_handoff or padding_safety) and config.model != "minimax_m3":
        raise ValueError("the MiniMax file receiver and padding overlay require the MiniMax M3 layout")
    # Overlay packages have a symlink to the stock __init__.py. Inspect the
    # active package directory itself, where Python resolves child modules.
    root = Path(sglang.__file__).absolute().parent
    bad = {rel: status for rel, status in verify_digests(
        root, file_handoff=file_handoff, minimax_padding_safety=padding_safety).items()
           if status != "ok"}
    broken = [r for r in resolve_symbols(root, config.model) if r["status"] != "ok"]
    if bad or broken:
        raise RuntimeError(f"pinned SGLang mismatch: {bad or broken}")
    state = dict(config=config, digest=config_sha256, patched=[], runtime=None, file_handoff=file_handoff,
                 chunk_bytes=config.memory["chunk_mib"] << 20)
    _STATE = state
    try:
        if index_vmm and file_handoff is not None:
            _guard_index_file_restore(state)
        dict(minimax_m3=_minimax_pool, dsa=_dsa_pool, deepseek_v4=_dsv4_pool)[config.model](state, torch)
        module = _coordinator(state, torch, dist)
        if config.model != "minimax_m3":
            _swap_coordinator(state, torch, module)
        _scheduler(state)
        _graphs(state)
        _trigger(state)
    except BaseException:
        _restore(state)
        _STATE = None
        raise
    return True


def uninstall():
    """Restore the pinned symbols, only while no pool or coordinator was built under the hooks."""
    global _STATE
    if _STATE is None:
        return False
    if _STATE.get("pool") is not None or _STATE.get("runtime") is not None:
        raise RuntimeError("elastic state exists in this process; start a new process to restore stock behavior")
    _restore(_STATE)
    _STATE = None
    return True

# ---- CPU dry run --------------------------------------------------------------------------------------------
# Planning geometry per model (one TP rank); a worker re-derives every value from its real pools. DeepSeek-V4
# counts C4 records (``device_tokens``, ``hot_slots``, ``page``) and its rows are page-padded C4 pages.
PRESETS = {
    "minimax_m3": dict(eligible="0-59", device_tokens=396_544, ratio=2, hot_slots=4096, slots=129, page=128,
                       row_bytes=256, buffers=2, followers=""),
    "dsa": dict(eligible="0-77", device_tokens=196_608, ratio=2, hot_slots=2048, slots=129, page=64,
                row_bytes=1152, buffers=1, followers=""),
    "deepseek_v4": dict(eligible="2-42:2", device_tokens=131_072, ratio=2, hot_slots=1024, slots=129, page=64,
                        row_bytes=37_440, buffers=1, followers=""),
}


def plan_layout(config, *, eligible, device_tokens, ratio, hot_slots, slots, page, row_bytes, buffers, **_):
    """The Layout and chunk pool a worker with this geometry would build (``Factory`` without a device)."""
    chunk = config.memory["chunk_mib"] << 20
    if config.model == "deepseek_v4":       # a row is a page of records; a logical page is 4 * page tokens
        stock = -(-(device_tokens + 4 * page) // page)                 # _num_dsv4_physical_kv_pages
        layout = em.Layout([], chunk_bytes=chunk, max_tokens=4 * device_tokens * ratio,
                           hot_rows=(stock - 1) * page, page_tokens=4 * page)
        shape = dict(pad_rows=1, tokens_per_row=4 * page, locs_per_row=page)
    else:
        stock = device_tokens + page
        layout = em.Layout([], chunk_bytes=chunk, max_tokens=device_tokens * ratio, hot_rows=device_tokens,
                           page_tokens=page)
        shape = dict(pad_rows=page)
    layout.specs = tuple(em.BufferSpec(f"{part}{layer}", row_bytes, em.SWITCHABLE, layer=layer, **shape)
                         for layer in eligible for part in ("k", "v")[:buffers])
    layout.base_anchor_layers = frozenset(config.managed if config.mode == "smooth" else ())
    stock_bytes = len(layout.specs) * stock * row_bytes
    chunks = stock_bytes // chunk
    if config.features.get("index_vmm", False):
        if config.model != "minimax_m3" or (page, row_bytes, buffers) != (128, 256, 2):
            raise ValueError("index_vmm dry run requires the MiniMax BF16 K-only geometry")
        layout.specs += tuple(mi.index_spec(layer, 256, page) for layer in eligible)
        chunks += len(eligible) * (layout.max_tokens + page) * 256 // chunk
    return layout, ep.Geometry(layout, chunks, hot_slots + page, slots - 1, hot_min=hot_slots + page)


def dry_run(root, config, model, geo):
    """Pinned-source check and per-level capacity of one rank: no torch, model or GPU."""
    from .dynamic_offload_device import parse_layers
    eligible = parse_layers(geo["eligible"])
    followers = parse_layers(geo["followers"]) if geo["followers"] else ()
    cost = ep.CostModel(ep.load_profile(config, REPO_ROOT))
    bound = config.resolve(eligible, followers=followers,
                           miss_rate=cost.ranking_rate)
    layout, geometry = plan_layout(bound, **dict(geo, eligible=eligible))
    digests, symbols = verify_digests(root), resolve_symbols(root, model)
    ok = all(v == "ok" for v in digests.values()) and all(s["status"] == "ok" for s in symbols)
    hot = geometry.hot_per_request * min(geometry.max_running, 64)
    return dict(status="pass" if ok else "fail", model=model, config_sha256=bound.digest,
                slo_evidence=("disabled" if bound.slo is None else "configured_measured_bounds"
                              if "measured_bounds" in bound.slo else "unverified_prediction"),
                resolved_config=bound.as_dict(), digests=digests, symbols=symbols,
                geometry={k: v for k, v in geo.items()}, chunks=geometry.chunks, hot_rows_at_64_requests=hot,
                levels=ep.describe_levels(bound, geometry, hot),
                trigger=f'POST /set_internal_state {{"server_args": {{"{LEVEL_KEY}": <level or null>}}}}',
                pending_hardware=list(PENDING_HARDWARE))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Elastic per-layer HiSparse: CPU dry run against pinned SGLang.")
    parser.add_argument("--config", type=Path, required=True, help="hisparse-elastic-v1 config")
    parser.add_argument("--sglang-src", type=Path, required=True, help="pinned checkout or its python/sglang")
    for key, value in PRESETS["minimax_m3"].items():
        parser.add_argument("--" + key.replace("_", "-"), type=str if key in ("eligible", "followers") else int,
                            default=None, help=f"default per model, e.g. {value!r}")
    args = parser.parse_args(argv)
    try:
        config, _ = ec.read(args.config)
        if config.model not in PRESETS:
            raise ValueError(f"no dry-run preset for {config.model}")
        geo = {key: getattr(args, key) if getattr(args, key) is not None else value
               for key, value in PRESETS[config.model].items()}
        root = args.sglang_src / "python" / "sglang" if (args.sglang_src / "python" / "sglang").is_dir() \
            else args.sglang_src
        report = dry_run(root, config, config.model, geo)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
