"""Install the GLM-5.3 dynamic overlay before vLLM imports (fork)."""
import json
import os
import sys
from pathlib import Path

from runtime import vllm_glm_layer_overlay as static

EXTRA = {
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.core.hisparse_coordinator",
    "vllm.v1.engine.core",
}


def _dynamic_core_patch(source):
    """Route _get_hisparse_hma_config through the dynamic builder."""
    anchor = ("    from runtime.vllm_glm_layer_policy import split_main_specs, "
              "hot_units as glm_hot_units\n")
    if source.count(anchor) != 1:
        raise ValueError("dynamic CORE anchor differs after the static GLM patch")
    branch = (
        "    import os as _os\n"
        "    if _os.environ.get('VLLM_GLM_DYNAMIC_CONFIG'):\n"
        "        from runtime.vllm_glm_dynamic_runtime import dynamic_hisparse_hma_config\n"
        "        return dynamic_hisparse_hma_config(\n"
        "            vllm_config, groups, available_memory, host_budget,\n"
        "            indexer_specs=indexer_specs, source_specs=source_specs,\n"
        "            regular_groups=regular_groups, log_layout=log_layout)\n")
    return source.replace(anchor, branch + anchor)


class DynamicLoader:
    def __init__(self, original, fullname, origin):
        self.original = original
        self.fullname = fullname
        self.origin = origin

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        raw = Path(self.origin).read_bytes()
        if self.fullname in static.PINS:
            source = static.patch_source(self.fullname, raw)
            if self.fullname == static.CORE:
                source = _dynamic_core_patch(source)
            exec(compile(source, self.origin, "exec"), module.__dict__)
        else:
            self.original.exec_module(module)
        if self.fullname == "vllm.v1.core.single_type_kv_cache_manager" and os.environ.get("VLLM_GLM_DYNAMIC_CONFIG"):
            from runtime.vllm_glm_dynamic_coordinator import install_manager_hooks
            install_manager_hooks(module)
        elif self.fullname == "vllm.v1.core.hisparse_coordinator" and os.environ.get("VLLM_GLM_DYNAMIC_CONFIG"):
            from runtime.vllm_glm_dynamic_config import load_config
            from runtime.vllm_glm_dynamic_coordinator import make_coordinator_class
            module.HiSparseCoordinator = make_coordinator_class(module.HiSparseCoordinator, load_config())
        elif self.fullname == "vllm.v1.engine.core" and os.environ.get("VLLM_GLM_DYNAMIC_CONFIG"):
            from runtime.vllm_glm_dynamic_engine import patch_source
            source = patch_source(raw).decode()
            exec(compile(source, self.origin, "exec"), module.__dict__)


class DynamicFinder:
    def __init__(self):
        self.modules = set(static.PINS)

    def find_spec(self, fullname, path=None, target=None):
        import importlib.machinery
        if fullname not in self.modules and fullname not in EXTRA:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None or spec.loader is None:
            raise ImportError(f"missing pinned vLLM module {fullname}")
        if fullname in self.modules:
            spec.loader = DynamicLoader(spec.loader, fullname, spec.origin)
        else:
            spec.loader = DynamicLoader(spec.loader, fullname, spec.origin)
        return spec


def _initial_placement(config):
    order = tuple(config["layer_order"])
    offloaded = sorted(order[:int(config["tiers"][0])])
    return dict(version=1, family="glm53", layer_count=78, offload_layers=offloaded)


def install():
    from runtime.vllm_glm_dynamic_config import load_config
    config = load_config()
    if "VLLM_GLM_LAYER_CONFIG" in os.environ:
        raise ValueError("dynamic GLM install must own the placement manifest")
    from runtime.vllm_glm_dynamic_registration import DynamicLayerRegistration
    import runtime.vllm_glm_layer_runtime as layer_runtime
    layer_runtime.LayerRegistration = DynamicLayerRegistration
    root = Path(os.environ.get("VLLM_GLM_DYNAMIC_ROOT", "/tmp/glm-dynamic"))
    root.mkdir(parents=True, exist_ok=True)
    placement = root / "initial-placement.json"
    placement.write_text(json.dumps(_initial_placement(config)))
    os.environ["VLLM_GLM_LAYER_CONFIG"] = str(placement)
    if any(name in sys.modules for name in static.PINS):
        raise ValueError("install GLM dynamic overlay before importing vLLM")
    if not any(isinstance(finder, DynamicFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, DynamicFinder())
    return dict(root=str(root), placement=str(placement), tiers=list(config["tiers"]),
                group_size=config["group_size"])
