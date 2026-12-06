"""GLM-5.3 dynamic gear tiers: followers reverse first, then low-miss owners.

Follower (shared-index) layers unload from the farthest follower back toward the
owner; once all 57 followers are offloaded, owners (index layers) unload in
ascending miss order. Follower gears are larger than owner gears.
"""
from hashlib import sha256
import json

GLM53_LAYERS = 78
GLM53_OWNERS = (0, 1, 2, *range(6, 78, 4))
GLM53_GROUPS = [[0], [1], *[list(range(start, start + 4)) for start in range(2, 78, 4)]]
FOLLOWER_GEAR_LAYERS = 9
OWNER_GEAR_LAYERS = 2


def reverse_followers(groups=GLM53_GROUPS):
    order = []
    for group in groups:
        order.extend(reversed(group[1:]))
    return order


def build_tiers(owner_miss=None, follower_gear=FOLLOWER_GEAR_LAYERS, owner_gear=OWNER_GEAR_LAYERS):
    followers = reverse_followers()
    if len(followers) != 57 or len(set(followers)) != 57:
        raise ValueError("GLM53 follower set must be 57 unique physical layers")
    owners = sorted(GLM53_OWNERS, key=lambda layer: ((owner_miss or {}).get(layer, 0.0), layer))
    layer_order = tuple(followers + owners)
    if set(layer_order) != set(range(GLM53_LAYERS)) or len(layer_order) != GLM53_LAYERS:
        raise ValueError("dynamic order must be a permutation of 78 layers")
    if any(layer in GLM53_OWNERS for layer in layer_order[:57]):
        raise ValueError("all followers must unload before any owner")
    if follower_gear < 1 or owner_gear < 1:
        raise ValueError("gear sizes must be positive")
    tiers = [0]
    remaining = 57
    while remaining:
        take = min(follower_gear, remaining)
        tiers.append(tiers[-1] + take)
        remaining -= take
    remaining = 21
    while remaining:
        take = min(owner_gear, remaining)
        tiers.append(tiers[-1] + take)
        remaining -= take
    if tiers[-1] != GLM53_LAYERS or tiers != sorted(set(tiers)):
        raise ValueError("tier boundaries must end at 78 and be strictly increasing")
    tier_layers = []
    for previous, current in zip(tiers, tiers[1:]):
        tier_layers.append(list(layer_order[previous:current]))
    for layers in tier_layers:
        if not layers:
            raise ValueError("empty dynamic gear")
    config = dict(
        schema="glm53-dynamic-tiers-v1",
        layer_count=GLM53_LAYERS,
        follower_gear_layers=follower_gear,
        owner_gear_layers=owner_gear,
        owner_miss=owner_miss or {},
        layer_order=list(layer_order),
        tiers=tiers,
        tier_layers=tier_layers,
        follower_tiers=sum(1 for layers in tier_layers if all(l not in GLM53_OWNERS for l in layers)),
    )
    config["tier_layers_sha256"] = sha256(json.dumps(tier_layers, separators=(",", ":")).encode()).hexdigest()
    return config


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--owner-miss", default=None, help="JSON {layer: miss_rate}")
    parser.add_argument("--follower-gear", type=int, default=FOLLOWER_GEAR_LAYERS)
    parser.add_argument("--owner-gear", type=int, default=OWNER_GEAR_LAYERS)
    args = parser.parse_args(argv)
    miss = json.loads(args.owner_miss) if args.owner_miss else None
    if miss is not None:
        miss = {int(k): float(v) for k, v in miss.items()}
    config = build_tiers(miss, args.follower_gear, args.owner_gear)
    with open(args.out, "x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: config[k] for k in ("tiers", "follower_tiers", "tier_layers_sha256")}, indent=2))


if __name__ == "__main__":
    main()

class GearState:
    """Monotonic gear controller: up on deficit, down after dwell under low pressure."""

    def __init__(self, config, *, dwell_steps=16, low_watermark_blocks=128):
        self.tiers = tuple(config["tiers"])
        self.tier_layers = tuple(tuple(row) for row in config["tier_layers"])
        if len(self.tiers) != len(self.tier_layers) + 1:
            raise ValueError("tier boundaries and tier layers disagree")
        if dwell_steps < 1 or low_watermark_blocks < 0:
            raise ValueError("invalid gear hysteresis")
        self.dwell_steps = dwell_steps
        self.low_watermark_blocks = low_watermark_blocks
        self.index = 0
        self.epoch = 0
        self.low_steps = 0

    @property
    def active_layers(self):
        return self.tiers[self.index]

    def offload_layers(self):
        return tuple(sorted(layer for row in self.tier_layers[: self.index] for layer in row))

    def step(self, *, deficit_blocks, free_blocks):
        if deficit_blocks > 0 and self.index + 1 < len(self.tiers):
            self.index += 1
            self.epoch += 1
            self.low_steps = 0
            return "scale_up", self.active_layers
        if deficit_blocks == 0 and free_blocks >= self.low_watermark_blocks and self.index > 0:
            self.low_steps += 1
            if self.low_steps >= self.dwell_steps:
                self.index -= 1
                self.epoch += 1
                self.low_steps = 0
                return "scale_down", self.active_layers
        return "hold", self.active_layers

DEFAULT_GEAR_TIERS = (0, 12, 24, 36, 48, 57, 63, 69, 74, 77)


def build_gear_tiers(tiers=DEFAULT_GEAR_TIERS, owner_miss=None):
    """Practical gear set: 5 follower gears + 4 owner gears, 9 graph captures."""
    followers = reverse_followers()
    owners = sorted(GLM53_OWNERS, key=lambda layer: ((owner_miss or {}).get(layer, 0.0), layer))
    layer_order = tuple(followers + owners)
    tiers = tuple(tiers)
    if (len(tiers) < 3 or tiers[0] != 0 or tiers[-1] not in (77, GLM53_LAYERS)
            or any(type(v) is not int for v in tiers)
            or any(a >= b for a, b in zip(tiers, tiers[1:]))):
        raise ValueError("gear boundaries must start at 0, strictly increase, end at 77 or 78")
    follower_boundaries = [v for v in tiers if v <= 57]
    owner_boundaries = [v for v in tiers if v > 57]
    if not follower_boundaries or not owner_boundaries:
        raise ValueError("gear set must contain both follower and owner gears")
    if tiers[len(follower_boundaries) - 1] != 57:
        raise ValueError("all followers must be offloaded before owner gears")
    tier_layers = [list(layer_order[a:b]) for a, b in zip(tiers, tiers[1:])]
    config = dict(
        schema="glm53-dynamic-tiers-v1",
        layer_count=GLM53_LAYERS,
        tiers=list(tiers),
        follower_tiers=len(follower_boundaries) - 1,
        owner_tiers=len(owner_boundaries),
        tier_layers=tier_layers,
        owner_miss=owner_miss or {},
        layer_order=list(layer_order),
        graph_captures=len(tiers) - 1,
    )
    config["tier_layers_sha256"] = sha256(json.dumps(tier_layers, separators=(",", ":")).encode()).hexdigest()
    return config
