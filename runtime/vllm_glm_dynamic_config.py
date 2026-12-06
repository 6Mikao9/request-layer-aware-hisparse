"""Immutable GLM-5.3 dynamic gear configuration (fork)."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

ENV = "VLLM_GLM_DYNAMIC_CONFIG"
SHA_ENV = "VLLM_GLM_DYNAMIC_CONFIG_SHA256"
LAYERS = 78


def parse_config(value):
    required = {"version", "family", "layer_count", "tp_size", "page_size", "layer_order", "tiers", "group_size"}
    optional = {"dwell_steps", "low_watermark_blocks", "reserve_blocks", "description"}
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - optional:
        raise ValueError("invalid GLM dynamic configuration schema")
    if value["version"] != 1 or type(value["version"]) is not int:
        raise ValueError("unsupported GLM dynamic configuration version")
    if value["family"] not in ("glm53",) or value["layer_count"] != LAYERS:
        raise ValueError("GLM dynamic requires the glm53 78-layer checkpoint")
    if value["tp_size"] not in (4, 8) or type(value["tp_size"]) is not int:
        raise ValueError("GLM dynamic requires TP4 or TP8")
    if value["page_size"] != 64 or type(value["page_size"]) is not int:
        raise ValueError("GLM dynamic requires 64-token pages")
    if type(value["group_size"]) is not int or not 1 <= value["group_size"] <= 4:
        raise ValueError("GLM dynamic group_size must be 1..4")
    order = value["layer_order"]
    if (type(order) is not list or len(order) != LAYERS
            or any(type(v) is not int for v in order) or sorted(order) != list(range(LAYERS))):
        raise ValueError("layer_order must be a permutation of 78 physical layers")
    tiers = value["tiers"]
    if (type(tiers) is not list or len(tiers) < 2 or tiers[0] < 1
            or any(type(v) is not int for v in tiers)
            or any(a >= b for a, b in zip(tiers, tiers[1:])) or tiers[-1] > LAYERS):
        raise ValueError("dynamic tiers must start at a nonzero offload and strictly increase")
    from runtime.vllm_glm_dynamic_policy import GLM53_OWNERS, GlmGearPolicy
    followers = [v for v in order[:57]]
    if any(v in GLM53_OWNERS for v in followers):
        raise ValueError("dynamic order must unload all 57 followers before owners")
    if any(v in GLM53_OWNERS for v in order[57:]) is False:
        raise ValueError("dynamic order must place all 21 owners after the followers")
    policy = GlmGearPolicy(tiers=tiers, layer_order=order, group_size=value["group_size"],
                           dwell_steps=value.get("dwell_steps", 16),
                           low_watermark_blocks=value.get("low_watermark_blocks", 128),
                           reserve_blocks=value.get("reserve_blocks", 32))
    return {**value, "layer_order": tuple(order), "tiers": tuple(tiers), "policy": policy}


@lru_cache(maxsize=1)
def load_config():
    if "VLLM_GLM_LAYER_CONFIG" in os.environ:
        raise ValueError("fixed and dynamic GLM startup configurations are exclusive")
    path = Path(os.environ[ENV])
    raw = path.read_bytes()
    expected = os.environ.get(SHA_ENV)
    if expected is None or sha256(raw).hexdigest() != expected:
        raise ValueError("GLM dynamic configuration requires its frozen launch SHA256")
    return parse_config(json.loads(raw))
