"""Pinned MiniMax protected attention and route-specific native V2 Graph capture."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
import logging
import os
import re

ATTENTION = "models/minimax_m3/common/sparse_attention.py"
GRAPH = "v1/worker/gpu/cudagraph_utils.py"
PINS = {
    ATTENTION:"187ea8d23cccc4f4425e30746ce87e8edfc4934a1192cf1713f459641028e47a",
    GRAPH:"bb80e8fae004db8fb4e78f4cd7854e9ae7b92dd04158233eef7e3bd25e087433",
}
ROUTE = ContextVar("minimax_dynamic_route", default=None)
LAYER = re.compile(r"(?:language_model\.)?model\.layers\.([0-9]+)\.self_attn\.attn")


def set_route(level, order):
    frozen = tuple(order)
    if (type(level) is not int or not 0<=level<=60 or level%5
            or any(type(layer) is not int for layer in frozen)
            or sorted(frozen)!=list(range(60))):
        raise ValueError("invalid MiniMax route level or order")
    ROUTE.set((level,frozen,frozenset(frozen[:level])))


def protected(layer):
    route = ROUTE.get()
    if route is None:
        return False
    cache = layer.hisparse_cache
    # The registered layer name is the same name used for per-layer bindings.
    name = getattr(layer,"layer_name",None)
    match = LAYER.fullmatch(name) if isinstance(name,str) else None
    if cache is None or match is None or not 0<=int(match[1])<60:
        raise ValueError("dynamic MiniMax cannot identify resident consumer layer")
    return int(match[1]) not in route[2]


def _replace(source, old, new):
    if source.count(old)!=1:
        raise ValueError("pinned dynamic attention anchor differs")
    return source.replace(old,new,1)


def patch_source(name, raw):
    if name not in PINS or sha256(raw).hexdigest()!=PINS[name]:
        raise ValueError("pinned dynamic graph/attention source differs")
    if name==GRAPH:
        return raw
    source = raw.decode()
    source = _replace(source,
        "            physical_topk = None\n            if cache is not None:\n",
        "            physical_topk = None\n"
        "            from runtime.vllm_dynamic_graph import protected\n"
        "            direct = cache is not None and protected(layer)\n"
        "            decode_cache, decode_bt = kv_cache, d.block_table\n"
        "            if direct:\n"
        "                assert cache.view is not None and cache.block_table is not None\n"
        "                if self.use_fp8_kv:\n"
        "                    raise ValueError('dynamic MiniMax resident path requires BF16 KV')\n"
        "                raw = cache.view.cache\n"
        "                decode_cache = raw.as_strided(\n"
        "                    (raw.shape[0], self.num_kv_heads, raw.shape[1], 2 * hd),\n"
        "                    (raw.stride(0), 2 * hd, raw.stride(1), 1),\n"
        "                )\n"
        "                decode_bt = cache.block_table\n"
        "            if cache is not None and not direct:\n")
    source = _replace(source,
        "                kv_cache,\n                decode_topk,\n                d.block_table,\n",
        "                decode_cache,\n                decode_topk,\n                decode_bt,\n")
    source = _replace(source,
        "                    if cache is not None\n                    else None\n",
        "                    if cache is not None and not direct\n                    else None\n")
    return source.encode()


def install_manager(module, order, levels=range(0,61,5)):
    """Pre-capture each route through the native factory, using distinct graph pools.

    Install before profiling/startup capture. Replaying an uncaptured level or
    descriptor fails instead of capturing against live input buffers.
    """
    graph_cls = module.ModelCudaGraphManager
    trace_routes = os.environ.get("VLLM_DYNAMIC_ROUTE_TRACE") == "1"
    order,levels = tuple(order),tuple(levels)
    if not levels or levels[0]!=0 or len(set(levels))!=len(levels):
        raise ValueError("expected unique dynamic capture levels starting at zero")
    for level in levels:
        token = ROUTE.set(None)
        try:
            set_route(level,order)
        finally:
            ROUTE.reset(token)
    capture, replay = graph_cls.capture, graph_cls.run_fullgraph
    profiling = ContextVar("dynamic_graph_profile_samples",default=None)
    native_profile = module.profile_cudagraph_memory
    native_estimate = module._extrapolate_full_graph_memory

    @wraps(native_profile)
    def profile(*args,**kwargs):
        token = profiling.set([])
        try:
            return native_profile(*args,**kwargs)
        finally:
            profiling.reset(token)

    @wraps(native_estimate)
    def estimate(samples,total):
        groups = profiling.get()
        if not groups:
            return native_estimate(samples,total)
        if [value for group in groups for value in group]!=samples or len(groups)!=len(levels):
            raise ValueError("dynamic Graph profiling samples lack route boundaries")
        return sum(native_estimate(group,total) for group in groups)

    @wraps(capture)
    def capture_levels(self,*args,**kwargs):
        if getattr(self,"_dynamic_graphs_by_level",None) is not None:
            raise ValueError("dynamic Graph manager already captured")
        if any(mode.name!="FULL" for mode in self._capture_descs):
            raise ValueError("dynamic Graph requires FULL_DECODE_ONLY capture")
        if self.use_breakable_cg:
            raise ValueError("dynamic routes require full non-breakable CUDA Graphs")
        original_graphs,original_pool = self.graphs,self.pool
        graphs,pools = {},{}
        token = ROUTE.set(None)
        try:
            for level in levels:
                set_route(level,order)
                self.graphs = {}
                self.pool = module.torch.cuda.graph_pool_handle()
                pools[level] = self.pool
                samples = self._capture_mem_samples
                start = len(samples) if samples is not None else 0
                capture(self,*args,**kwargs)
                if samples is not None:
                    groups = profiling.get()
                    if groups is None or len(samples)==start:
                        raise ValueError("dynamic Graph profiling did not record route samples")
                    groups.append(samples[start:])
                if not self.graphs:
                    raise ValueError("native dynamic capture produced no graphs")
                graphs[level] = self.graphs
            if any(set(entries)!=set(graphs[0]) for entries in graphs.values()):
                raise ValueError("route-specific Graph buckets differ")
        finally:
            self.graphs,self.pool = original_graphs,original_pool
            ROUTE.reset(token)
        self._dynamic_graph_pools = pools
        self._dynamic_graphs_by_level = graphs
        self.graphs = graphs[0]

    @wraps(replay)
    def replay_level(self,desc,*args,**kwargs):
        route = ROUTE.get()
        if route is None or route[1]!=order:
            raise ValueError("dynamic Graph replay lacks matching worker route")
        graphs = getattr(self,"_dynamic_graphs_by_level",{})
        if route[0] not in graphs or desc not in graphs[route[0]]:
            raise ValueError("dynamic Graph route/bucket was not captured")
        if trace_routes:
            seen = getattr(self, "_dynamic_observed_graph_routes", set())
            key = (route[0], desc.num_tokens)
            if key not in seen:
                from vllm.distributed import get_tp_group
                logging.getLogger("vllm.hisparse.dynamic.graph").info("dynamic_graph_replay %s", json.dumps(dict(
                    rank=get_tp_group().rank_in_group, offload_layers=route[0],
                    bucket=desc.num_tokens, captured=True)))
                seen.add(key)
                self._dynamic_observed_graph_routes = seen
        prior = self.graphs
        self.graphs = graphs[route[0]]
        try:
            return replay(self,desc,*args,**kwargs)
        finally:
            self.graphs = prior

    graph_cls.capture = capture_levels
    graph_cls.run_fullgraph = replay_level
    module.profile_cudagraph_memory = profile
    module._extrapolate_full_graph_memory = estimate
