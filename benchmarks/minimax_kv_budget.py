"""Startup-only byte budget for the pinned SGLang MiniMax benchmark."""

from functools import wraps
import importlib
import json
import logging
import os

ENV = "MINIMAX_GPU_KV_BUDGET_BYTES"
RECORD_ENV = "MINIMAX_RECORD_KV_PROFILE"
LOGGER = logging.getLogger(__name__)


def _agree(module, target, available, error):
    parallel = module.get_parallel()
    local = (target, available, error)
    peers = [local]
    if parallel.launch_world_size > 1:
        dist = module.torch.distributed
        group = parallel.world_group.cpu_group
        if group is None or dist.get_world_size(group) != parallel.launch_world_size:
            raise RuntimeError("KV budget requires the complete native CPU world group")
        peers = [None] * parallel.launch_world_size
        dist.all_gather_object(peers, local, group=group)
    LOGGER.info("%s", json.dumps({
        "event": "minimax_kv_budget_profile",
        "target_bytes": target,
        "profiled_bytes": available,
        "world_votes": peers,
    }))
    if any(t != target or type(a) is not int or a < target or e is not None
           for t, a, e in peers):
        raise RuntimeError(f"KV byte budget rejected by native profile: {peers!r}")


def install(target_bytes=None, *, module=None):
    """Install before ModelRunner initialization on every participating rank."""
    if target_bytes is None:
        raw = os.environ.get(ENV)
        if raw is None:
            return False
        if not raw.isascii() or not raw.isdecimal():
            raise ValueError(f"{ENV} requires a positive decimal byte count")
        target_bytes = int(raw)
    if type(target_bytes) is not int or target_bytes <= 0:
        raise ValueError("KV byte budget must be a positive integer")
    if os.environ.get(RECORD_ENV) == "1":
        raise ValueError("record-only KV profiling conflicts with the fixed KV byte budget")
    if module is None:
        module = importlib.import_module("sglang.srt.mem_cache.kv_cache_configurator")
    cls = module.KVCacheConfigurator
    profile = cls._profile_available_bytes
    resolve = cls._resolve_memory_pool_config
    if getattr(profile, "_minimax_kv_record_only", False):
        raise RuntimeError("record-only KV profiling is already installed")
    installed = getattr(profile, "_minimax_kv_budget_bytes", None)
    if installed is not None:
        if installed != target_bytes:
            raise RuntimeError("KV byte budget already installed with another target")
        return False

    @wraps(profile)
    def fixed_profile(self, pre_model_load_memory):
        try:
            available = profile(self, pre_model_load_memory)
        except ValueError as error:
            # Native negative-budget validation can fail after its free-memory
            # collective. Publish that refusal before any rank sizes its pool.
            _agree(module, target_bytes, None, str(error))
            raise
        _agree(module, target_bytes, available, None)
        return target_bytes

    @wraps(resolve)
    def record_config(self, pre_model_load_memory):
        config = resolve(self, pre_model_load_memory)
        LOGGER.info("%s", json.dumps({
            "event": "minimax_kv_budget_config",
            "target_bytes": target_bytes,
            "max_total_num_tokens": config.max_total_num_tokens,
            "max_running_requests": config.max_running_requests,
        }))
        return config

    fixed_profile._minimax_kv_budget_bytes = target_bytes
    cls._profile_available_bytes = fixed_profile
    cls._resolve_memory_pool_config = record_config
    return True


def _observe(module, instance, event, **fields):
    parallel = module.get_parallel()
    dist = module.torch.distributed
    world_size = parallel.launch_world_size
    rank = dist.get_rank() if dist.is_initialized() else 0 if world_size == 1 else None
    LOGGER.info("%s", json.dumps(dict(
        event=event, world_rank=rank, world_size=world_size, local_cuda_device=instance.gpu_id,
        **fields,
    )))


def install_record_only(*, module=None):
    """Record native startup results without applying a cap or adding collectives."""
    enabled = os.environ.get(RECORD_ENV)
    if enabled in (None, "0"):
        return False
    if enabled != "1":
        raise ValueError(f"{RECORD_ENV} must be 0 or 1")
    if ENV in os.environ:
        raise ValueError("record-only KV profiling conflicts with the fixed KV byte budget")
    if module is None:
        module = importlib.import_module("sglang.srt.mem_cache.kv_cache_configurator")
    cls = module.KVCacheConfigurator
    profile, resolve = cls._profile_available_bytes, cls._resolve_memory_pool_config
    if getattr(profile, "_minimax_kv_budget_bytes", None) is not None:
        raise RuntimeError("a fixed KV byte budget is already installed")
    if getattr(profile, "_minimax_kv_record_only", False):
        return False

    @wraps(profile)
    def observed_profile(self, pre_model_load_memory):
        available = profile(self, pre_model_load_memory)
        _observe(module, self, "minimax_kv_profile_observed", profiled_bytes=available)
        return available

    @wraps(resolve)
    def observed_config(self, pre_model_load_memory):
        config = resolve(self, pre_model_load_memory)
        _observe(module, self, "minimax_kv_pool_config_observed",
                 max_total_num_tokens=config.max_total_num_tokens,
                 max_running_requests=config.max_running_requests,
                 mem_fraction_static=config.mem_fraction_static)
        return config

    observed_profile._minimax_kv_record_only = True
    cls._profile_available_bytes = observed_profile
    cls._resolve_memory_pool_config = observed_config
    return True
