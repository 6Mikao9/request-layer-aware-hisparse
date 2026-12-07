"""Opt-in startup-only hooks; preserve installed framework sources and kernels."""
import functools
import importlib.abc
import importlib.machinery
import os
import sys

from benchmarks.model_storage_audit import memory_snapshot


def _wrap(owner, name, prefix, model=False, before=True):
    original = getattr(owner, name, None)
    if original is None or getattr(original, "_startup_memory_audit", False):
        return

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        suffix = kwargs.get("group_desc", kwargs.get("group_name", ""))
        stage = prefix + "." + name + ("[" + suffix + "]" if isinstance(suffix, str) and suffix else "")
        # CUDA may be Python-initialized while the rank has not selected its
        # device. mem_get_info there can materialize a context on default GPU0.
        if before and name != "init_parallel_runtime":
            memory_snapshot(stage + ".before")
        if name == "load_model" and os.environ.get("HISPARSE_MEMORY_AUDIT_STOP_BEFORE_WEIGHTS") == "1":
            raise RuntimeError("MEMORY_AUDIT_EXPECTED_STOP_BEFORE_WEIGHTS")
        result = original(*args, **kwargs)
        instance = args[0] if args else None
        memory_snapshot(stage + ".after",
                        getattr(instance, "model", None) if model else None)
        return result

    wrapped._startup_memory_audit = True
    setattr(owner, name, wrapped)


def bind(module):
    name = module.__name__
    if name == "sglang.srt.distributed.bootstrap":
        for fn in ("init_parallel_runtime", "maybe_init_shared_mooncake_transfer_engine",
                   "_init_parallel_groups", "init_distributed_environment",
                   "initialize_model_parallel", "_prewarm_nccl",
                   "_prewarm_tp_lm_head_all_to_all", "_prewarm_eplb_p2p",
                   "measure_pre_model_load_memory"):
            _wrap(module, fn, "sglang.bootstrap")
    elif name == "sglang.srt.distributed.parallel_state":
        _wrap(module.GroupCoordinator, "__init__", "sglang.GroupCoordinator")
        for fn in ("init_world_group", "init_model_parallel_group"):
            _wrap(module, fn, "sglang.parallel_state")
        for fn in ("init_process_group", "new_group"):
            _wrap(module.torch.distributed, fn, "torch.distributed")
    elif ".device_communicators." in name:
        for cls in ("PyNcclCommunicator", "PcieIpcCommunicator", "CustomAllreduce",
                    "TorchSymmMemCommunicator", "PyMscclppCommunicator"):
            obj = getattr(module, cls, None)
            if obj is not None:
                _wrap(obj, "__init__", name + "." + cls)
    else:
        cls = getattr(module, "ModelRunner", None) or getattr(module, "GPUModelRunner", None)
        if cls is not None:
            for fn in ("__init__", "load_model", "alloc_memory_pool",
                       "initialize_kv_cache", "init_cuda_graphs", "capture_model"):
                _wrap(cls, fn, name, model=fn == "load_model", before=fn != "__init__")


class Finder(importlib.abc.MetaPathFinder):
    targets = {"sglang.srt.distributed.bootstrap", "sglang.srt.model_executor.model_runner",
               "sglang.srt.distributed.parallel_state"} | {
        "sglang.srt.distributed.device_communicators." + name for name in
        ("pynccl", "pcie_ipc_ar", "custom_all_reduce", "torch_symm_mem", "pymscclpp")}

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None:
            return None
        original = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                original.exec_module(module)
                bind(module)

        spec.loader = Loader()
        return spec


def install():
    if os.environ.get("HISPARSE_MEMORY_AUDIT_DIR") and not any(isinstance(f, Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, Finder())
