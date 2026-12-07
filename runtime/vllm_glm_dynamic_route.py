"""GLM attention routes for dynamic tiers.

Every physical layer registers its own native HiSparse index group, so it keeps
both views: the full-history resident pages and the host-backed hot buffer.
At the current tier a resident layer converts the owner's logical Top-K
straight to rows of its resident pages. An offloaded follower is resolved and
gathered on a side stream as soon as its owner's Top-K exists, and waits for its
own event at the consumer. An offloaded owner uses the native swap-in.

The static GLM overlay anchors call ``LayerRegistration``,
``stage_at_resident_owner`` and ``early_result`` from this module in dynamic mode.
"""
from runtime import vllm_glm_dynamic_graph as route
from runtime import vllm_glm_dynamic_manifest as dm
from runtime.vllm_glm_layer_policy import Placement


def _cuda():
    from torch import cuda
    return cuda


def _capturing(cuda):
    return bool(cuda.is_current_stream_capturing())


class LayerPrefetch:
    """One owner's offloaded followers, resolved and gathered after its Top-K."""

    def __init__(self, cuda, stream):
        self.cuda = cuda
        self.stream = stream
        self.ready = {}
        self.plan = None

    def register(self, layer):
        self.ready[layer] = self.cuda.Event()

    def submit(self, followers, topk, metadata):
        if self.plan is not None:
            raise RuntimeError("GLM follower prefetch plan was not fully consumed")
        first = followers[0][1].cache(0).runtime
        compute = self.cuda.current_stream(first.device)
        plan_ready = self.cuda.Event()
        plan_ready.record(compute)
        rows_by_layer = {}
        self.stream.wait_event(plan_ready)
        with self.cuda.stream(self.stream):
            for layer, group in followers:
                cache = group.cache(0)
                runtime = cache.runtime
                if cache.source_block_table is None or runtime.hot.block_size != metadata.block_size:
                    raise RuntimeError("GLM follower prefetch needs a bound native KV layout")
                rows = runtime._step_rows(topk.shape[0])
                runtime._resolve_residency(
                    resident=cache, req_id_per_token=group.request_ids[:topk.shape[0]],
                    block_table=cache.source_block_table, topk_indices=topk, block_size=metadata.block_size,
                    source_block_size=metadata.block_size, return_valid_counts=True, shared_rows=rows)
                runtime._swap_rows(rows)
                self.ready[layer].record(self.stream)
                rows_by_layer[layer] = rows
        self.plan = dict(rows=rows_by_layer, tokens=topk.shape[0], capturing=_capturing(self.cuda),
                         plan_ready=plan_ready)

    def pending(self, layer):
        return self.plan is not None and layer in self.plan["rows"]

    def consume(self, layer, group, tokens, return_valid_counts):
        plan = self.plan
        if plan is None or layer not in plan["rows"]:
            raise RuntimeError("GLM follower consumed a stale or missing prefetch plan")
        if plan["tokens"] != tokens:
            raise RuntimeError("GLM follower batch changed after resolving its prefetch plan")
        if plan["capturing"] != _capturing(self.cuda):
            raise RuntimeError("GLM follower prefetch plan crosses a Graph capture boundary")
        rows = plan["rows"].pop(layer)
        runtime = group.cache(0).runtime
        self.cuda.current_stream(runtime.device).wait_event(self.ready[layer])
        if not plan["rows"]:
            # The next resolve follows these waits on the compute stream; the
            # backing workspace is persistent.
            self.plan = None
        shared = runtime.index_group.shared_topk
        indices = shared.physical_topk_indices[rows]
        return (indices, shared.valid_topk_counts[rows]) if return_valid_counts else indices


class Registry:
    """Per-model layer table shared by every attention layer's registration."""

    def __init__(self, backbone, cfg, manifest):
        topology = dm.topology_from_config(cfg.model_config.hf_text_config)
        if topology != manifest.topology:
            raise ValueError("GLM dynamic manifest owners differ from the checkpoint")
        check_engine(cfg, manifest)
        self.manifest = manifest
        self.owners = topology.owners
        self.groups = {}
        self.prefetch = {}
        self.backbone = backbone
        self.stream = None
        self.prefetch_enabled = manifest.switches["cross_layer_prefetch"]

    def add(self, layer, group):
        owner = self.owners[layer]
        if layer in self.groups or (layer != owner and owner not in self.groups):
            raise ValueError("GLM layers must register once, owners before their followers")
        self.groups[layer] = group
        group._glm_dynamic_layer = layer
        group._glm_dynamic_owner = owner
        group._glm_dynamic_registry = self
        if layer != owner and self.prefetch_enabled:
            cuda = _cuda()
            if self.stream is None:
                self.stream = cuda.Stream(device=group.cache(0).runtime.device)
            self.prefetch.setdefault(owner, LayerPrefetch(cuda, self.stream)).register(layer)

    def followers(self, owner):
        return [(layer, self.groups[layer]) for layer in range(owner + 1, len(self.owners))
                if self.owners[layer] == owner]


def check_engine(cfg, manifest):
    p = cfg.parallel_config
    hisparse = cfg.attention_config.hisparse_config
    if (p.tensor_parallel_size != manifest.tp_size or p.world_size != p.tensor_parallel_size
            or p.pipeline_parallel_size != 1 or p.decode_context_parallel_size != 1
            or p.prefill_context_parallel_size != 1 or cfg.speculative_config is not None
            or cfg.cache_config.enable_prefix_caching or hisparse is None
            or getattr(hisparse, "device_buffer_size", None) != manifest.data["geometry"]["device_buffer_size"]
            or cfg.cache_config.cache_dtype not in ("auto", "bfloat16")
            or str(cfg.model_config.dtype) != "torch.bfloat16" or cfg.cache_config.block_size != dm.PAGE_TOKENS):
        raise ValueError("GLM dynamic tiers need the manifest TP, BF16 MLA KV, native HiSparse with the "
                         "manifest device buffer, 64-token pages, no prefix caching and no speculation")


class LayerRegistration:
    """One native HiSparse index group per physical layer."""

    def __init__(self, backbone, prefix):
        self.backbone = backbone
        self.prefix = prefix

    def register_layer(self, is_index_producing_layer, cfg, **kwargs):
        from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder

        registry = getattr(self.backbone, "_glm_dynamic_registry", None)
        if registry is None:
            registry = self.backbone._glm_dynamic_registry = Registry(self.backbone, cfg, dm.load_manifest())
        layer = Placement("glm53", dm.LAYERS, frozenset()).layer_id(self.prefix)
        if is_index_producing_layer != (registry.owners[layer] == layer):
            raise ValueError(f"runtime selector disagrees with checkpoint at {self.prefix}")
        builder = SparseMLAIndexGroupBuilder(self.backbone.logical_topk_indices, self.backbone.max_decode_rows)
        # The pinned group patch selects native host-backed groups by this flag.
        builder._glm_offloaded = True
        group, index = builder.register_layer(is_index_producing_layer, cfg, **kwargs)
        if index != 0:
            raise ValueError("each GLM dynamic layer must own its index group")
        registry.add(layer, group)
        return group, index


def pure_single_decode(metadata):
    return (metadata.num_decode_tokens > 0 and metadata.num_decode_tokens == metadata.num_actual_tokens
            and metadata.decode_max_query_len == 1)


def stage_at_resident_owner(group, idx, topk, metadata):
    """At an owner's attention, submit its offloaded followers for this tier."""
    registry = getattr(group, "_glm_dynamic_registry", None)
    if registry is None or idx != 0 or not pure_single_decode(metadata):
        return
    layer = group._glm_dynamic_layer
    prefetch = registry.prefetch.get(layer)
    if prefetch is None or group._glm_dynamic_owner != layer or route.ROUTE.get() is None:
        return
    followers = [(f, g) for f, g in registry.followers(layer) if route.offloaded(f)]
    if not followers:
        return
    rows = metadata.num_decode_tokens
    for _, follower in followers:
        follower.prepare_for_batch(0, metadata)
    prefetch.submit(followers, topk[:rows], metadata)


def direct_topk(group, topk, metadata, return_valid_counts, convert=None):
    """Resident pages of one layer, addressed like the native resident fallback."""
    if convert is None:
        from vllm.v1.attention.backends.mla.sparse_utils import triton_convert_req_index_to_global_index
        convert = triton_convert_req_index_to_global_index
    cache = group.cache(0)
    tokens = topk.shape[0]
    out = group.physical_topk_indices[:tokens]
    counts = group.valid_topk_counts[:tokens]
    convert(group.request_ids[:tokens], cache.block_table, topk, BLOCK_SIZE=metadata.block_size,
            BLOCK_STRIDE_ROWS=cache.view.attention_block_stride, NUM_TOPK_TOKENS=topk.shape[1],
            return_valid_counts=return_valid_counts, out=out,
            valid_counts_out=counts if return_valid_counts else None)
    return (out, counts) if return_valid_counts else out


def early_result(group, idx, topk, metadata, return_valid_counts):
    """Answer a decode conversion for this tier, or return None for the native path."""
    registry = getattr(group, "_glm_dynamic_registry", None)
    if registry is None or idx != 0 or metadata.decode_max_query_len != 1:
        return None
    layer = group._glm_dynamic_layer
    offloaded = route.offloaded(layer)
    if offloaded is None:
        # Profile and dummy runs have no worker route: use the native swap-in.
        return None
    if not offloaded:
        route.note(layer, "direct")
        return direct_topk(group, topk, metadata, return_valid_counts)
    prefetch = registry.prefetch.get(group._glm_dynamic_owner)
    if prefetch is not None and prefetch.pending(layer):
        route.note(layer, "prefetched")
        return prefetch.consume(layer, group, topk.shape[0], return_valid_counts)
    route.note(layer, "native")
    return None
