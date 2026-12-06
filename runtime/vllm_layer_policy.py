"""CPU-only contracts for a frozen vLLM per-layer policy and future GLM planning."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re


ENV = "VLLM_PER_LAYER_CONFIG"
MINIMAX_LAYERS = 60
_NAME = re.compile(
    r"(?:language_model\.)?model\.layers\.(0|[1-9][0-9]*)\.self_attn"
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*",
    re.ASCII,
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate policy JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class LayerPolicy:
    """The startup snapshot. Callers retain this instance for the worker lifetime."""

    mode: str = "native"
    offload_layers: tuple[int, ...] = ()
    pack_hot_groups: bool = False

    def __post_init__(self):
        mask = self.offload_layers
        if self.mode not in ("fixed", "native"):
            raise ValueError("layer policy mode must be fixed or native")
        if type(self.pack_hot_groups) is not bool or (self.mode == "native" and self.pack_hot_groups):
            raise ValueError("hot-group packing requires a boolean fixed-layer policy switch")
        if type(mask) is not tuple or any(type(layer) is not int or not 0 <= layer < MINIMAX_LAYERS for layer in mask):
            raise ValueError("offload layers must be integer MiniMax physical layer IDs")
        if len(set(mask)) != len(mask):
            raise ValueError("duplicate offload layer")
        if self.mode == "native" and mask:
            raise ValueError("native layer policy requires an empty offload list")
        if self.mode == "fixed" and not 0 < len(mask) < MINIMAX_LAYERS:
            raise ValueError("fixed layer policy requires 1 to 59 offloaded layers")
        object.__setattr__(self, "offload_layers", tuple(sorted(mask)))

    def is_offloaded(self, name: str) -> bool:
        """Check the static policy for a main-attention layer name."""
        if self.mode == "native":
            return False
        match = _NAME.fullmatch(name) if type(name) is str else None
        if match is None or not 0 <= (layer := int(match[1])) < MINIMAX_LAYERS:
            raise ValueError("expected a canonical MiniMax attention layer name")
        return layer in self.offload_layers

    def canonical_manifest(self) -> bytes:
        manifest = dict(version=1, family="minimax", layer_count=MINIMAX_LAYERS,
                        mode=self.mode, offload_layers=list(self.offload_layers))
        if self.pack_hot_groups:
            manifest["pack_hot_groups"] = True
        return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")

    @property
    def manifest_sha256(self) -> str:
        return sha256(self.canonical_manifest()).hexdigest()


def parse_layer_policy(manifest):
    required = {"version", "family", "layer_count", "mode", "offload_layers"}
    if (type(manifest) is not dict or not required <= set(manifest)
            or set(manifest) - required - {"pack_hot_groups"}):
        raise ValueError("unexpected or missing vLLM layer policy fields")
    if type(manifest["version"]) is not int or manifest["version"] != 1:
        raise ValueError("expected vLLM layer policy version 1")
    if manifest["family"] != "minimax":
        raise ValueError("vLLM layer policy runtime currently supports only MiniMax")
    if type(manifest["layer_count"]) is not int or manifest["layer_count"] != MINIMAX_LAYERS:
        raise ValueError("vLLM MiniMax layer policy requires 60 physical layers")
    if type(manifest["offload_layers"]) is not list:
        raise ValueError("offload_layers must be a JSON list")
    return LayerPolicy(manifest["mode"], tuple(manifest["offload_layers"]),
                       manifest.get("pack_hot_groups", False))


def load_layer_policy(*, env=None):
    """Read once at startup; missing configuration selects the native no-op."""
    env = os.environ if env is None else env
    if ENV not in env:
        return LayerPolicy()
    filename = env[ENV]
    if not filename:
        raise ValueError(f"{ENV} must name a policy JSON file")
    return parse_layer_policy(json.loads(Path(filename).read_bytes(), object_pairs_hook=_unique_object))


def reverse_shared_followers_order(index_groups, *, layer_count):
    """Plan followers only from explicit groups with their owner first.

    Walk from each group's tail toward its owner, breaking depth ties by
    descending physical layer ID. No owner is ordered without miss evidence.
    Pass the physical model layer count to detect omitted terminal groups.
    """
    if type(index_groups) not in (list, tuple) or not index_groups:
        raise ValueError("expected nonempty physical index groups")
    members = []
    for group in index_groups:
        if (type(group) not in (list, tuple) or not group
                or any(type(layer) is not int or layer < 0 for layer in group)
                or any(layer >= next_layer for layer, next_layer in zip(group, group[1:]))):
            raise ValueError("index group must have a leader followed by increasing physical layer IDs")
        members.extend(group)
    if len(set(members)) != len(members):
        raise ValueError("physical index groups overlap")
    if (sorted(members) != list(range(len(members)))
            or (layer_count is not None and (type(layer_count) is not int or layer_count != len(members)))):
        raise ValueError("index groups do not cover every physical layer")

    followers = []
    for depth in range(1, max(map(len, index_groups))):
        followers.extend(sorted((group[-depth] for group in index_groups if len(group) > depth), reverse=True))
    return tuple(followers)


def reverse_non_index_then_low_miss_order(index_groups, per_layer_max_rank_miss, *, layer_count=None):
    """Append owners in increasing max-rank miss order to the follower plan."""
    followers = reverse_shared_followers_order(index_groups, layer_count=layer_count)
    leaders = [group[0] for group in index_groups]
    count = len(followers) + len(leaders)
    if not isinstance(per_layer_max_rank_miss, Mapping):
        raise ValueError("expected layer-to-max-rank miss rates")
    for layer, rate in per_layer_max_rank_miss.items():
        if (type(layer) is not int or not 0 <= layer < count
                or type(rate) not in (int, float) or not 0 <= rate <= 1 or not isfinite(rate)):
            raise ValueError("invalid physical layer or max-rank miss rate")
    if any(leader not in per_layer_max_rank_miss for leader in leaders):
        raise ValueError("missing max-rank miss rate for an index leader")

    leaders.sort(key=lambda layer: (per_layer_max_rank_miss[layer], layer))
    return followers + tuple(leaders)
