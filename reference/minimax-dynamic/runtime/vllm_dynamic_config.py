"""Immutable opt-in configuration for the MiniMax dynamic vLLM port."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

ENV = "VLLM_DYNAMIC_LAYER_CONFIG"


def parse_config(value):
    required = {"version", "layer_order", "group_size", "tp_size"}
    coordinator_options = {"active_reclaim_extra_blocks", "restore_count_short_circuit",
                           "active_reclaim_inflight_native", "candidate_page_linear_scan",
                           "exact_sealed_hot_demand", "active_reclaim_batch_margin_blocks",
                           "sealed_decode_margin_blocks", "sealed_decode_page_fence",
                           "sealed_decode_prewarm_requests", "sealed_decode_backup_pages"}
    optional = {"reserve_blocks", "low_watermark_blocks", "dwell_steps", "max_up_tranches"} | coordinator_options
    if (type(value) is not dict or not required <= value.keys()
            or value.keys() - required - optional or value["version"] != 1
            or type(value["version"]) is not int):
        raise ValueError("invalid dynamic MiniMax configuration schema")
    from runtime.vllm_dynamic_policy import DynamicPolicy
    if type(value["tp_size"]) is not int or value["tp_size"] not in (4, 8):
        raise ValueError("dynamic MiniMax requires TP4 or TP8")
    extra = value.get("active_reclaim_extra_blocks", 0)
    if type(extra) is not int or extra < 0:
        raise ValueError("active_reclaim_extra_blocks must be a nonnegative integer")
    margin = value.get("active_reclaim_batch_margin_blocks", 0)
    if type(margin) is not int or margin < 0:
        raise ValueError("active_reclaim_batch_margin_blocks must be a nonnegative integer")
    if margin and extra:
        raise ValueError("choose one active reclaim batching policy")
    sealed_margin = value.get("sealed_decode_margin_blocks", 0)
    if type(sealed_margin) is not int or sealed_margin < 0:
        raise ValueError("sealed_decode_margin_blocks must be a nonnegative integer")
    if type(value.get("sealed_decode_page_fence", False)) is not bool:
        raise ValueError("sealed_decode_page_fence must be boolean")
    prewarm = value.get("sealed_decode_prewarm_requests", 0)
    if type(prewarm) is not int or prewarm < 0:
        raise ValueError("sealed_decode_prewarm_requests must be a nonnegative integer")
    if prewarm and (sealed_margin or not value.get("sealed_decode_page_fence")
                    or not value.get("active_reclaim_inflight_native")):
        raise ValueError("sealed decode prewarm requires in-flight page fencing and no initial free-block target")
    backup = value.get("sealed_decode_backup_pages", 0)
    if type(backup) is not int or backup < 0:
        raise ValueError("sealed_decode_backup_pages must be a nonnegative integer")
    if backup and (not value.get("sealed_decode_page_fence")
                   or not value.get("active_reclaim_inflight_native")):
        raise ValueError("sealed decode backup requires in-flight page fencing")
    if type(value.get("active_reclaim_inflight_native", False)) is not bool:
        raise ValueError("active_reclaim_inflight_native must be boolean")
    if type(value.get("restore_count_short_circuit", False)) is not bool:
        raise ValueError("restore_count_short_circuit must be boolean")
    if type(value.get("candidate_page_linear_scan", False)) is not bool:
        raise ValueError("candidate_page_linear_scan must be boolean")
    if type(value.get("exact_sealed_hot_demand", False)) is not bool:
        raise ValueError("exact_sealed_hot_demand must be boolean")
    policy_args = {k: v for k, v in value.items()
                   if k not in {"version", "tp_size"} | coordinator_options}
    DynamicPolicy(**policy_args)
    return {**value, "layer_order": tuple(value["layer_order"])}


@lru_cache(maxsize=1)
def load_config():
    if "VLLM_PER_LAYER_CONFIG" in os.environ:
        raise ValueError("dynamic and fixed-layer startup configurations are exclusive")
    path = Path(os.environ[ENV])
    raw = path.read_bytes()
    expected = os.environ.get("VLLM_DYNAMIC_LAYER_SHA256")
    if expected is None or sha256(raw).hexdigest() != expected:
        raise ValueError("dynamic configuration requires its frozen launch SHA256")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate dynamic configuration key: " + key)
            result[key] = value
        return result
    return parse_config(json.loads(raw, object_pairs_hook=unique))
