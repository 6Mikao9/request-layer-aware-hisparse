"""Pinned dynamic port composed with the existing vLLM host/PD corrections.

Changes only this process's imported symbols. Installed engine files stay read-only.
The unconfigured baseline imports none of these overrides.
"""
from functools import wraps
from hashlib import sha256
import importlib.abc
import importlib.machinery
import json
import logging
import os
from pathlib import Path
import sys

from runtime.vllm_dynamic_config import load_config

CORE = "vllm.v1.core.kv_cache_utils"
COORDINATOR = "vllm.v1.core.hisparse_coordinator"
MANAGERS = "vllm.v1.core.single_type_kv_cache_manager"
SCHEDULER = "vllm.v1.core.sched.scheduler"
WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker"
CONNECTOR = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector"
GRAPH = "vllm.v1.worker.gpu.cudagraph_utils"
ATTENTION = "vllm.models.minimax_m3.common.sparse_attention"
ENGINE = "vllm.v1.engine.core"
PD = "benchmarks.vllm_hma_wave_connector"
PINS = {
    CORE: "36cc21acbf82211c51d520bafd20602b066d05bf22a509394d6f5953ded9e51f",
    COORDINATOR: "f47e9c869f4092867522df3d48a1d00ef5300e79a8a2ff11141625e295f7f94f",
    MANAGERS: "687320e8a2309bdca8c3ba500bae1a4f78d4a70f9786380aca6fac901ac111f0",
    SCHEDULER: "22269886a69a1d2265d624f1c7907a646398efb546b942d9032172d0ec9700a6",
    WORKER: "ea0165566e0a8fb9a923364cfd5edf5685adf3861c19c51d77cfa41e79f3ed1f",
    CONNECTOR: "8bb2e0fe678e053505a84af01ed7c1fba0b18f0d5f9d8741424a094880f81e2a",
    GRAPH: "bb80e8fae004db8fb4e78f4cd7854e9ae7b92dd04158233eef7e3bd25e087433",
    ATTENTION: "187ea8d23cccc4f4425e30746ce87e8edfc4934a1192cf1713f459641028e47a",
    ENGINE: "f990e260cebf0826d08cfd30955c0c7a85b9af00504841b91759ca5bc7b036f6",
}
LOG = logging.getLogger("vllm.hisparse.dynamic.overlay")


def install_core(module, config):
    original = module._get_hisparse_hma_config

    @wraps(original)
    def build(vllm_config, *args, **kwargs):
        import inspect
        from runtime.vllm_dynamic_layout import repack_dynamic_config
        bound = inspect.signature(original).bind(vllm_config, *args, **kwargs)
        bound.apply_defaults()
        available = bound.arguments["available_memory"]
        if vllm_config.parallel_config.tensor_parallel_size != config["tp_size"]:
            raise ValueError("dynamic configuration TP differs from engine TP")
        native = original(vllm_config, *args, **kwargs)
        result, receipt = repack_dynamic_config(
            native, config["layer_order"], config["group_size"],
            available_memory=available,
            profiling_blocks=(vllm_config.cache_config.num_gpu_blocks_override
                              if available == 0 else None), vllm_config=vllm_config)
        if bound.arguments.get("log_layout", True):
            LOG.info("MiniMax dynamic fixed-address layout: %s", receipt)
        return result

    module._get_hisparse_hma_config = build


def install_scheduler(module):
    original = module.Scheduler.schedule

    @wraps(original)
    def schedule(self, *args, **kwargs):
        owner = self.kv_cache_manager.hisparse_coordinator
        # A waiting request is pressure, not an opportunity to repatriate pages.
        # Native allocation performs the high-pressure observation with exact needs.
        if not self.waiting and not getattr(self, "skipped_waiting", ()):
            owner.observe_pressure(required_blocks=0)
        return original(self, *args, **kwargs)

    module.Scheduler.schedule = schedule


def install_worker(module, config):
    from runtime.vllm_dynamic_graph import ROUTE, set_route
    set_route(0, config["layer_order"])
    order=tuple(config["layer_order"])
    routes={tuple(sorted(order[:level])):(level,order,frozenset(order[:level]))
            for level in range(0,61,config.get("group_size",5))}
    cls = module.HiSparseConnectorWorker
    original_start, original_updates = cls.start_step, cls.take_transfer_updates

    def accept_route(self, command):
        if command is None or not hasattr(command, "route_layers"):
            raise ValueError("dynamic worker requires an explicit scheduler route")
        route = tuple(command.route_layers)
        if route not in routes or type(command.epoch) is not int or command.epoch<0:
            raise ValueError("dynamic worker received a non-prefix layer route")
        prior_route = getattr(self, "_dynamic_worker_route", ())
        prior_epoch = getattr(self, "_dynamic_worker_epoch", -1)
        if command.epoch<prior_epoch or command.epoch==prior_epoch and prior_route!=route:
            raise ValueError("dynamic worker received a stale or inconsistent route epoch")
        if command.epoch != prior_epoch:
            import re
            import torch.distributed as dist
            from vllm.distributed import get_tp_group
            tp = get_tp_group()
            votes = [None] * tp.world_size
            expected = (command.epoch, route)
            dist.all_gather_object(votes, expected, group=tp.cpu_group)
            if any(vote != expected for vote in votes):
                raise RuntimeError("dynamic route differs across TP workers")
            # An unseen intermediate down/up can recycle hot addresses even
            # when a layer is offloaded at both endpoints. Aborted proposals
            # also leave epoch gaps; conservatively clearing on a gap is safe.
            changed = (set(prior_route) | set(route) if command.epoch>prior_epoch+1
                       else set(prior_route) ^ set(route))
            for name, handle in zip(self.cache_layer_names, self.cache_handles, strict=True):
                match = re.search(r"\.layers\.(\d+)\.", name)
                if match is None:
                    raise ValueError("dynamic hot-state reset cannot identify its layer")
                if int(match[1]) in changed:
                    # A restored request may later receive different physical
                    # hot blocks. Never allow its old LRU tags to hit those blocks.
                    handle.runtime.reset_hot_state()
            self._dynamic_worker_route = route
            self._dynamic_worker_epoch = command.epoch
        ROUTE.set(routes[route])

    @wraps(original_start)
    def start(self, metadata, *args, **kwargs):
        accept_route(self, metadata.command)
        original_start(self, metadata, *args, **kwargs)
        command = metadata.command
        if command.restore_pages:
            from runtime.vllm_dynamic_transfer import restore_pages
            done = restore_pages(self, command.restore_pages)
            completed = getattr(self, "_dynamic_completed_restores", [])
            completed.extend(done)
            self._dynamic_completed_restores = completed

    @wraps(original_updates)
    def updates(self):
        enqueued, completed = original_updates(self)
        done = getattr(self, "_dynamic_completed_restores", [])
        self._dynamic_completed_restores = []
        # Restore waits for every rank before returning. Each rank contributes
        # exactly one acknowledgement, unlike native shared-host D2H writers.
        return enqueued + done, completed + done

    cls.accept_dynamic_route = accept_route
    cls.start_step, cls.take_transfer_updates = start, updates


def install_connector(module):
    """Bind the committed route before an external connector imports KV.

    Native MultiConnector binds every child before starting any child, but
    starts the external importer before HiSparse. Publishing in start_step is
    therefore too late for an import that follows a pressure transition.
    Native I/O submission order and restore fencing remain unchanged.
    """
    cls=module.HiSparseConnector
    original=cls.bind_connector_metadata

    @wraps(original)
    def bind(self, metadata):
        original(self, metadata)
        if self.connector_worker is None:
            raise ValueError("dynamic route binding requires a connector worker")
        self.connector_worker.accept_dynamic_route(metadata.command)

    cls.bind_connector_metadata=bind


def after_import(name, module, config):
    if name == CORE:
        install_core(module, config)
    elif name == COORDINATOR:
        from runtime.vllm_dynamic_coordinator import make_coordinator_class
        module.HiSparseCoordinator = make_coordinator_class(module.HiSparseCoordinator, config)
    elif name == MANAGERS:
        from runtime.vllm_dynamic_coordinator import install_manager_hooks
        install_manager_hooks(module, attest_candidate_scan=config.get("candidate_page_linear_scan", False))
    elif name == SCHEDULER:
        install_scheduler(module)
    elif name == WORKER:
        install_worker(module, config)
    elif name == CONNECTOR:
        install_connector(module)
    elif name == GRAPH:
        from runtime.vllm_dynamic_graph import install_manager
        install_manager(module, config["layer_order"], levels=range(0, 61, config["group_size"]))
    elif name == PD:
        install_pd(module, config)


def install_pd(connector, config):
    from benchmarks.vllm_dynamic_pd import install as install_import
    if not os.environ.get("VLLM_HMA_SSD_WAVE") or os.environ.get("VLLM_HMA_SOURCE_LAYOUT_OUT"):
        raise ValueError("dynamic PD requires an existing same-TP producer wave and witnesses")
    raw = Path(os.environ["VLLM_DYNAMIC_P_WITNESSES"]).read_bytes()
    if sha256(raw).hexdigest() != os.environ.get("VLLM_DYNAMIC_P_WITNESSES_SHA256"):
        raise ValueError("dynamic producer witness manifest changed")
    manifest = json.loads(raw)
    if (type(manifest) is not dict or set(manifest) != {"version", "source_layouts"}
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or type(manifest["source_layouts"]) is not list
            or len(manifest["source_layouts"]) != config["tp_size"]
            or any(type(path) is not str or not Path(path).is_absolute()
                   for path in manifest["source_layouts"])):
        raise ValueError("dynamic PD requires one absolute native producer witness per rank")
    output = Path(os.environ["VLLM_DYNAMIC_RECEIPTS"])
    if not output.is_dir():
        raise ValueError("create private dynamic receipt directory before launch")
    if config["group_size"] != 5:
        raise ValueError("dynamic PD is currently qualified only for five-layer grouping")
    install_import(config["layer_order"], dict(enumerate(manifest["source_layouts"])), output,
                   connector=connector)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PINS and not (fullname == PD and os.environ.get("VLLM_HMA_SSD_WAVE")):
            return None
        # Delegate through the existing PD probe finder so its durability,
        # selector, lifecycle and virtual-PD fixes are not accidentally bypassed.
        following = False
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                following = True
                continue
            if following and hasattr(finder, "find_spec"):
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
        if spec is None or spec.loader is None or not spec.origin:
            raise ImportError("missing pinned dynamic engine module " + fullname)
        raw = Path(spec.origin).read_bytes()
        if fullname in PINS and sha256(raw).hexdigest() != PINS[fullname]:
            raise ValueError("dynamic vLLM source pin differs: " + fullname)
        original, origin = spec.loader, spec.origin
        config = load_config()

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                if fullname == ENGINE:
                    from runtime.vllm_dynamic_engine import patch_source
                    exec(compile(patch_source(raw), origin, "exec"), module.__dict__)
                    if os.environ.get("VLLM_HMA_PERSISTENT_WAVE") == "1":
                        from benchmarks.vllm_persistent_wave_runtime import install_engine
                        install_engine(module)
                elif fullname == ATTENTION:
                    from runtime.vllm_dynamic_graph import patch_source, ATTENTION as relative
                    source = patch_source(relative, raw)
                    exec(compile(source, origin, "exec"), module.__dict__)
                    # Preserve the explicitly opt-in teacher diagnostic hook.
                    if os.environ.get("VLLM_MINIMAX_TEACHER_PARITY"):
                        from benchmarks.vllm_minimax_teacher_parity import install_sparse_attention
                        install_sparse_attention(module)
                else:
                    original.exec_module(module)
                after_import(fullname, module, config)

        spec.loader = Loader()
        return spec


def install():
    load_config()
    if any(name in sys.modules for name in (*PINS, PD)):
        raise RuntimeError("install the dynamic overlay before importing vLLM")
    if not any(isinstance(finder, Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder())
