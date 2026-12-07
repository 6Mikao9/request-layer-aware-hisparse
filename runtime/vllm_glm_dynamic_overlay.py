"""Install GLM-5.3 dynamic tiers into the pinned r29 vLLM before it is imported.

Changes only this process's imported symbols; installed engine files stay
read-only. The fixed GLM placement and the MiniMax dynamic port are exclusive.
"""
from functools import wraps
import importlib.abc
import json
import logging
import os
from pathlib import Path
import sys

from runtime import vllm_glm_dynamic_engine as engine
from runtime import vllm_glm_dynamic_graph as graph
from runtime import vllm_glm_dynamic_manifest as dm
from runtime import vllm_glm_layer_overlay as static

ROUTE_MODULE = "runtime.vllm_glm_dynamic_route"
RUNTIME = "vllm.v1.hisparse.runtime"
WORKER = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker"
CONNECTOR = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector"
COORDINATOR = "vllm.v1.core.hisparse_coordinator"
MANAGERS = "vllm.v1.core.single_type_kv_cache_manager"
SCHEDULER = "vllm.v1.core.sched.scheduler"
GRAPH = "vllm.v1.worker.gpu.cudagraph_utils"
ENGINE = "vllm.v1.engine.core"
# Host fixes shared with the r29 PD probe; GLM attention anchors shared with the fixed port.
HOST = (static.CORE, RUNTIME, WORKER, CONNECTOR)
ATTENTION = (static.MLA, static.GROUP, static.FLASH, static.COMMON)
DELEGATED = {
    COORDINATOR: "f47e9c869f4092867522df3d48a1d00ef5300e79a8a2ff11141625e295f7f94f",
    MANAGERS: "687320e8a2309bdca8c3ba500bae1a4f78d4a70f9786380aca6fac901ac111f0",
    SCHEDULER: "22269886a69a1d2265d624f1c7907a646398efb546b942d9032172d0ec9700a6",
    GRAPH: graph.PIN,
}
MODULES = (*HOST, *ATTENTION, *DELEGATED, ENGINE)
BACKING_ENV = ("VLLM_HMA_VERIFIED_RESIDENT_BACKING", "VLLM_HMA_PUBLISH_BACKING_AT_DECODE_BOUNDARY")
LOG = logging.getLogger("vllm.hisparse.glm_dynamic.overlay")


def source_for(name, raw):
    """Bytes to execute for a module this overlay loads itself."""
    from benchmarks import vllm_minimax_host as host

    if name in HOST:
        return host.patch(name, raw).encode()
    if name in ATTENTION:
        return static.patch_source(name, raw, runtime=ROUTE_MODULE).encode()
    if name == ENGINE:
        return engine.patch_source(raw)
    raise KeyError(name)


def install_core(module, manifest):
    from runtime.vllm_glm_dynamic_layout import repack_dynamic_config
    import inspect

    original = module._get_hisparse_hma_config

    @wraps(original)
    def build(vllm_config, *args, **kwargs):
        bound = inspect.signature(original).bind(vllm_config, *args, **kwargs)
        bound.apply_defaults()
        if vllm_config.parallel_config.tensor_parallel_size != manifest.tp_size:
            raise ValueError("dynamic manifest TP differs from engine TP")
        available = bound.arguments["available_memory"]
        native = original(vllm_config, *args, **kwargs)
        result, receipt = repack_dynamic_config(
            native, manifest, available_memory=available,
            profiling_blocks=vllm_config.cache_config.num_gpu_blocks_override if available == 0 else None)
        if bound.arguments.get("log_layout", True):
            LOG.info("GLM dynamic per-layer layout %s", dm.emit("scheduler", dict(event="glm_dynamic_layout",
                                                                                   **receipt)))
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


def _rank():
    from vllm.distributed import get_tp_group
    return get_tp_group().rank_in_group


def install_binding(module):
    """Publish the bound KV layout so graphs captured against another one never replay."""
    cls = module.HiSparseConnectorWorker
    original = cls.initialize

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        graph.bind((self.hot_backing.data_ptr(), self.request_state_indices.data_ptr()))

    cls.initialize = initialize


def after_import(name, module, manifest, force_plan):
    from runtime import vllm_glm_dynamic_transfer as transfer

    switches = manifest.switches
    parity = bool(os.environ.get("VLLM_GLM_TEACHER_PARITY"))
    if name == static.FLASH and parity:
        # Opt-in same-prefix logits and consumed-row diagnostics from the kit.
        from benchmarks.vllm_glm_teacher_parity import install_flashmla_sparse
        install_flashmla_sparse(module)
    if name == SCHEDULER and parity and os.environ.get("VLLM_GLM_INITIAL_BATCH_GATE") == "1":
        from benchmarks.vllm_glm_teacher_parity import install_initial_batch_gate
        install_initial_batch_gate(module)
    if name == static.CORE:
        install_core(module, manifest)
    elif name == COORDINATOR:
        from runtime.vllm_glm_dynamic_coordinator import make_coordinator_class
        module.HiSparseCoordinator = make_coordinator_class(module.HiSparseCoordinator, manifest,
                                                            force_plan=force_plan)
    elif name == MANAGERS:
        from runtime.vllm_glm_dynamic_coordinator import install_manager_hooks
        install_manager_hooks(module, attest_candidate_scan=switches["candidate_page_linear_scan"])
    elif name == SCHEDULER:
        install_scheduler(module)
    elif name == WORKER:
        transfer.install_worker(module, manifest)
        install_binding(module)
    elif name == CONNECTOR:
        transfer.install_connector(module)
    elif name == GRAPH and switches["per_tier_graphs"]:
        graph.install_manager(module, manifest, rank=_rank)


def check_launch_environment(manifest, environ=os.environ):
    """Fail before vLLM starts when the launch disagrees with the frozen switches."""
    switches = manifest.switches
    expected = (switches["verified_resident_backing"], switches["decode_boundary_publication"])
    actual = tuple(environ.get(key) == "1" for key in BACKING_ENV)
    if expected != actual:
        raise ValueError(f"launch environment {dict(zip(BACKING_ENV, actual))} disagrees with the "
                         f"manifest backing switches {expected}")
    for key in ("VLLM_GLM_LAYER_CONFIG", "VLLM_DYNAMIC_LAYER_CONFIG", "VLLM_PER_LAYER_CONFIG"):
        if key in environ:
            raise ValueError(f"{key} selects another layer placement")
    if environ.get("VLLM_GLM_SIDESTREAM"):
        raise ValueError("the fixed-placement side-stream switch does not apply to dynamic tiers")


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, manifest, force_plan):
        self.manifest = manifest
        self.force_plan = force_plan

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in MODULES:
            return None
        # Delegate through later finders (for example the r29 PD probe) so their
        # scheduler and runner hooks still apply to modules this overlay leaves alone.
        following, spec = False, None
        for finder in sys.meta_path:
            if finder is self:
                following = True
                continue
            if following and hasattr(finder, "find_spec"):
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
        if spec is None or spec.loader is None or not spec.origin:
            raise ImportError("missing pinned GLM dynamic module " + fullname)
        raw = Path(spec.origin).read_bytes()
        if fullname in DELEGATED and dm.sha256(raw).hexdigest() != DELEGATED[fullname]:
            raise ValueError("GLM dynamic vLLM source pin differs: " + fullname)
        original, origin = spec.loader, spec.origin
        manifest, force_plan = self.manifest, self.force_plan

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                if fullname in DELEGATED:
                    original.exec_module(module)
                else:
                    exec(compile(source_for(fullname, raw), origin, "exec"), module.__dict__)
                after_import(fullname, module, manifest, force_plan)

        spec.loader = Loader()
        return spec


def install():
    manifest = dm.load_manifest()
    force_plan = dm.load_force_plan(manifest)
    check_launch_environment(manifest)
    if any(name in sys.modules for name in MODULES):
        raise RuntimeError("install the GLM dynamic overlay before importing vLLM")
    if not any(isinstance(finder, Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder(manifest, force_plan))
    record = dict(event="glm_dynamic_install", pid=os.getpid(), manifest_digest=manifest.digest,
                  manifest_file_sha256=manifest.file_sha256, formal=manifest.data["formal"],
                  force_plan_digest=force_plan["digest"] if force_plan else None, modules=list(MODULES))
    LOG.info("%s", dm.emit(f"install-{os.getpid()}", record))
    return json.loads(json.dumps(record))
