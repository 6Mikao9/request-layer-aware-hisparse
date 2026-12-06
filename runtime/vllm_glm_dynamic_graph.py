"""Per-tier FULL decode CUDA Graph capture and replay for GLM dynamic tiers.

Port of reference/minimax-dynamic/runtime/vllm_dynamic_graph.py. Each frozen
tier gets its own graph set and pool, captured with that tier's route. Replay
takes the set of the route the worker accepted for this step and refuses an
uncaptured tier or bucket, or a graph whose KV binding was replaced.
"""
from contextvars import ContextVar
from functools import wraps
import logging

from runtime import vllm_glm_dynamic_manifest as dm

PIN = "bb80e8fae004db8fb4e78f4cd7854e9ae7b92dd04158233eef7e3bd25e087433"
ROUTE = ContextVar("glm_dynamic_route", default=None)
# The worker publishes the live KV binding: (hot backing, request-state map) pointers.
BINDING = {"live": None, "generation": 0}
# Attention routes taken while a tier is being captured: direct, prefetched, native.
CAPTURE_TALLY = {}
LOG = logging.getLogger("vllm.hisparse.glm_dynamic.graph")


def set_route(tier, epoch, manifest=None):
    manifest = manifest or dm.load_manifest()
    if type(tier) is not int or not 0 <= tier < len(manifest.tiers) or type(epoch) is not int or epoch < 0:
        raise ValueError("invalid GLM dynamic route tier or epoch")
    ROUTE.set((tier, epoch, manifest.offloaded(tier)))


def offloaded(layer):
    """True or False under the accepted route; None outside any route (profile runs)."""
    route = ROUTE.get()
    return None if route is None else layer in route[2]


def note(layer, kind):
    """Remember how a layer read its KV; capture receipts count these per tier."""
    CAPTURE_TALLY[layer] = kind


def bind(live):
    """Record a new KV binding; graphs captured against the old one stop replaying."""
    BINDING["generation"] += 1
    BINDING["live"] = (BINDING["generation"], *live)


def install_manager(module, manifest, *, rank=lambda: 0):
    """Capture every tier through the native factory, each in its own graph pool.

    Install before profiling and startup capture. Replaying an uncaptured tier,
    bucket or binding fails instead of capturing against live input buffers.
    """
    tiers = range(len(manifest.tiers))
    graph_cls = module.ModelCudaGraphManager
    capture, replay, dispatch = graph_cls.capture, graph_cls.run_fullgraph, graph_cls.dispatch
    profiling = ContextVar("glm_dynamic_graph_profile_samples", default=None)
    native_profile = module.profile_cudagraph_memory
    native_estimate = module._extrapolate_full_graph_memory

    @wraps(native_profile)
    def profile(*args, **kwargs):
        token = profiling.set([])
        try:
            return native_profile(*args, **kwargs)
        finally:
            profiling.reset(token)

    @wraps(native_estimate)
    def estimate(samples, total):
        groups = profiling.get()
        if not groups:
            return native_estimate(samples, total)
        if [value for group in groups for value in group] != samples or len(groups) != len(tiers):
            raise ValueError("dynamic Graph profiling samples lack tier boundaries")
        return sum(native_estimate(group, total) for group in groups)

    @wraps(capture)
    def capture_tiers(self, *args, **kwargs):
        if getattr(self, "_glm_graphs_by_tier", None) is not None:
            raise ValueError("dynamic Graph manager already captured")
        if any(mode.name != "FULL" for mode in self._capture_descs):
            raise ValueError("GLM dynamic tiers require FULL_DECODE_ONLY capture")
        if self.use_breakable_cg:
            # A follower prefetch plan and its events must live in one captured
            # segment; breakable piecewise graphs would split them.
            raise ValueError("GLM dynamic tiers require full non-breakable decode graphs")
        profiling_capture = self._capture_mem_samples is not None
        live = BINDING["live"]
        if live is None and not profiling_capture:
            raise ValueError("GLM dynamic Graph capture requires a bound HiSparse KV layout")
        original_graphs, original_pool = self.graphs, self.pool
        graphs, pools, composition = {}, {}, {}
        token = ROUTE.set(None)
        try:
            for tier in tiers:
                set_route(tier, 0, manifest)
                self.graphs = {}
                self.pool = module.torch.cuda.graph_pool_handle()
                pools[tier] = self.pool
                samples = self._capture_mem_samples
                start = len(samples) if samples is not None else 0
                CAPTURE_TALLY.clear()
                capture(self, *args, **kwargs)
                kinds = list(CAPTURE_TALLY.values())
                composition[tier] = {kind: kinds.count(kind) for kind in sorted(set(kinds))}
                if samples is not None:
                    groups = profiling.get()
                    if groups is None or len(samples) == start:
                        raise ValueError("dynamic Graph profiling did not record tier samples")
                    groups.append(samples[start:])
                if not self.graphs:
                    raise ValueError("native dynamic capture produced no graphs")
                graphs[tier] = self.graphs
            if any(set(entries) != set(graphs[0]) for entries in graphs.values()):
                raise ValueError("tier-specific Graph buckets differ")
        finally:
            self.graphs, self.pool = original_graphs, original_pool
            ROUTE.reset(token)
        self._glm_graph_pools = pools
        self._glm_graphs_by_tier = graphs
        self._glm_graph_binding = live
        self._glm_replays = {}
        self.graphs = graphs[manifest.initial_tier]
        if not profiling_capture:
            LOG.info("%s", dm.emit(f"worker-rank-{rank()}", dict(
                event="glm_dynamic_graph_capture", rank=rank(), tiers=len(graphs),
                buckets=sorted(desc.num_tokens for desc in graphs[0]), binding_generation=live[0],
                routes={str(tier): counts for tier, counts in composition.items()})))

    @wraps(dispatch)
    def dispatch_tier(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs):
        desc = dispatch(self, num_reqs, num_tokens, uniform_token_count, *args, **kwargs)
        route = ROUTE.get()
        if (route is not None and getattr(self, "_glm_graphs_by_tier", None) and num_tokens
                and uniform_token_count == 1 and desc.cg_mode.name == "NONE"):
            # A pure decode batch without a captured bucket runs eagerly.
            misses = self.__dict__.setdefault("_glm_misses", set())
            if (route[1], num_tokens) not in misses:
                misses.add((route[1], num_tokens))
                LOG.info("%s", dm.emit(f"worker-rank-{rank()}", dict(
                    event="glm_dynamic_graph_miss", rank=rank(), epoch=route[1], tier=route[0],
                    num_tokens=num_tokens, num_reqs=num_reqs)))
        return desc

    @wraps(replay)
    def replay_tier(self, desc, *args, **kwargs):
        route = ROUTE.get()
        graphs = getattr(self, "_glm_graphs_by_tier", {})
        if route is None or route[0] not in graphs or desc not in graphs[route[0]]:
            raise ValueError("dynamic Graph tier or bucket was not captured")
        if self._glm_graph_binding != BINDING["live"]:
            raise ValueError("dynamic Graph was captured against a replaced KV binding")
        tier, epoch, _ = route
        key = (epoch, tier)
        counts = self._glm_replays
        if key not in counts:
            # One receipt per route epoch lists the replays of the previous one.
            for (old_epoch, old_tier), buckets in counts.items():
                LOG.info("%s", dm.emit(f"worker-rank-{rank()}", dict(
                    event="glm_dynamic_graph_replays", rank=rank(), epoch=old_epoch, tier=old_tier,
                    replays={str(k): v for k, v in sorted(buckets.items())})))
            counts.clear()
            counts[key] = {}
        buckets = counts[key]
        buckets[desc.num_tokens] = buckets.get(desc.num_tokens, 0) + 1
        prior = self.graphs
        self.graphs = graphs[tier]
        try:
            return replay(self, desc, *args, **kwargs)
        finally:
            self.graphs = prior

    graph_cls.capture = capture_tiers
    graph_cls.run_fullgraph = replay_tier
    graph_cls.dispatch = dispatch_tier
    module.profile_cudagraph_memory = profile
    module._extrapolate_full_graph_memory = estimate
