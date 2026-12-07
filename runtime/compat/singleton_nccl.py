"""Experimental reuse of SGLang singleton NCCL groups during worker startup."""
from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import inspect
import os
import sys


_DEVICE_ROLES = {"attn_cp:device", "moe_dp:device", "moe_ep:device", "pp:device", "self_pp:device"}
_PARALLEL_STATE = "sglang.srt.distributed.parallel_state"
_BOOTSTRAP = "sglang.srt.distributed.bootstrap"


def install(parallel_state):
    """Bind the private fixed-worker experiment after parallel_state import."""
    if os.environ.get("HISPARSE_REUSE_SINGLETON_NCCL") != "1":
        return False
    original = parallel_state.initialize_model_parallel
    if getattr(original, "_hisparse_singleton_nccl", False):
        return True
    if any(getattr(parallel_state, name, None) is not None for name in ("_TP", "_PP")):
        raise RuntimeError("Singleton NCCL experiment must bind before model-parallel groups are built")
    dist = parallel_state.torch.distributed
    cuda = parallel_state.torch.cuda
    native_destroy = dist.destroy_process_group
    init_signature = inspect.signature(original)
    started = False
    references = {}

    @functools.wraps(original)
    def initialize_model_parallel(*args, **kwargs):
        nonlocal started
        if started:
            raise RuntimeError("Singleton NCCL experiment permits one model-parallel startup per worker")
        init_call = init_signature.bind(*args, **kwargs)
        init_call.apply_defaults()
        if (
            init_call.arguments.get("recovered_rank")
            or init_call.arguments.get("rank_offset")
            or init_call.arguments.get("max_world_size") is not None
        ):
            raise RuntimeError("Singleton NCCL experiment requires fixed, unrecovered workers")
        started = True
        native_new = dist.new_group
        signature = inspect.signature(native_new)
        standard = {
            "ranks", "timeout", "backend", "pg_options",
            "use_local_synchronization", "group_desc", "device_id",
            "sort_ranks",
        }
        if not {"ranks", "timeout", "backend", "pg_options", "group_desc",
                "use_local_synchronization"}.issubset(signature.parameters):
            raise RuntimeError("Unrecognized torch.distributed.new_group signature")
        local_rank = dist.get_rank()
        device = None
        cache = {}

        @functools.wraps(native_new)
        def new_group(*group_args, **group_kwargs):
            nonlocal device
            call = signature.bind(*group_args, **group_kwargs)
            call.apply_defaults()
            params = call.arguments
            ranks = params.get("ranks")
            if (
                set(params) - standard
                or not isinstance(ranks, (tuple, list))
                or len(ranks) != 1
                or type(ranks[0]) is not int
                or params.get("backend") != "nccl"
                or params.get("pg_options") is not None
                or params.get("timeout") != parallel_state._MODEL_PARALLEL_GROUP_TIMEOUT
                or params.get("use_local_synchronization") is not False
                or params.get("device_id") is not None
                or params.get("sort_ranks", True) is not True
                or params.get("group_desc") not in _DEVICE_ROLES
            ):
                return native_new(*group_args, **group_kwargs)
            key = (ranks[0], params["timeout"])
            member = local_rank == ranks[0]
            if member:
                if not cuda.is_initialized():
                    raise RuntimeError("Singleton NCCL startup requires CUDA already initialized on the rank device")
                current = cuda.current_device()
                if device is not None and device != current:
                    raise RuntimeError("CUDA device changed during singleton NCCL startup")
                device = current
            if key not in cache:
                group = native_new(*group_args, **group_kwargs)
                cache[key] = group
                if member:
                    references[id(group)] = (group, 1)
                return group
            group = cache[key]
            if member:
                references[id(group)] = (group, references[id(group)][1] + 1)
            return group

        # The same all-rank startup order yields the same keys on every rank.
        # Restore native group creation immediately, including on failure.
        dist.new_group = new_group
        try:
            return original(*args, **kwargs)
        finally:
            dist.new_group = native_new

    @functools.wraps(native_destroy)
    def destroy_process_group(group=None):
        if group is None:
            result = native_destroy()
            references.clear()
            return result
        key = id(group)
        if key not in references:
            return native_destroy(group)
        saved, count = references[key]
        if count > 1:
            references[key] = (saved, count - 1)
            return None
        result = native_destroy(group)
        del references[key]
        return result

    initialize_model_parallel._hisparse_singleton_nccl = True
    parallel_state.initialize_model_parallel = initialize_model_parallel
    dist.destroy_process_group = destroy_process_group
    return True


class _ParallelStateLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        install(module)

    def __getattr__(self, name):
        return getattr(self.loader, name)


class _ParallelStateFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _PARALLEL_STATE:
            return None
        if target is not None:
            raise RuntimeError("Cannot reload parallel_state during the singleton NCCL experiment")
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _ParallelStateLoader(spec.loader)
        return spec


def install_import_hook():
    """Enable the experiment without importing SGLang or Torch early."""
    if os.environ.get("HISPARSE_REUSE_SINGLETON_NCCL") != "1":
        return False
    module = sys.modules.get(_PARALLEL_STATE)
    if module is not None:
        original = module.initialize_model_parallel
        bootstrap = sys.modules.get(_BOOTSTRAP)
        if bootstrap is not None and getattr(bootstrap, "_PARALLEL_INITIALISED", False):
            if not getattr(original, "_hisparse_singleton_nccl", False):
                raise RuntimeError("Singleton NCCL experiment must bind before parallel bootstrap")
        install(module)
        # This pinned SGLang bootstrap imports the function by name. Update
        # that already-loaded alias, leaving unrelated wrappers intact.
        if bootstrap is not None and getattr(bootstrap, "initialize_model_parallel", None) is original:
            bootstrap.initialize_model_parallel = module.initialize_model_parallel
    if not any(isinstance(finder, _ParallelStateFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _ParallelStateFinder())
    return True
