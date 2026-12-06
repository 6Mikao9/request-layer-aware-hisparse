"""GLM-5.3 78-layer 64-token dynamic per-layer offload policy (follower tiers -> post-S57 owner tiers)."""
from dataclasses import dataclass
from hashlib import sha256
import json

GLM53_LAYERS = 78
GLM53_OWNERS = (0, 1, 2, *range(6, 78, 4))
GLM53_GROUPS = [[0], [1], *[list(range(start, start + 4)) for start in range(2, 78, 4)]]
DEFAULT_TIERS = (0, 19, 38, 57, 65, 73, 78)


def default_glm53_order(owner_miss_rates=None):
    """Order 57 followers group-tail first, then 21 owners (tail owners/singletons carefully ordered)."""
    from runtime.vllm_layer_policy import reverse_shared_followers_order
    followers = list(reverse_shared_followers_order(GLM53_GROUPS, layer_count=GLM53_LAYERS))
    assert len(followers) == 57
    if owner_miss_rates is None:
        owner_miss_rates = {o: 0.0 for o in GLM53_OWNERS}
    # Keep final 3-layer owner (74 -> owns 74,75,76,77) and singleton owners explicit:
    # Sort owners ascending by miss rate, breaking ties cleanly (leave final group [74..77] and singletons tracked).
    owners = sorted(GLM53_OWNERS, key=lambda o: (owner_miss_rates.get(o, 0.0), o))
    return tuple(followers + owners)


@dataclass
class GlmDynamicState:
    tiers: tuple[int, ...]
    layer_order: tuple[int, ...]
    tier_index: int = 0
    epoch: int = 0
    steps_below_low: int = 0
    dwell_steps: int = 4
    low_watermark_blocks: int = 128

    def active_count(self) -> int:
        return self.tiers[self.tier_index]

    def offload_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self.layer_order[:self.active_count()]))

    def owner_status(self) -> dict:
        off = set(self.offload_layers())
        res_owner_off_follower = []
        cross_tier_groups = []
        for g in GLM53_GROUPS:
            owner = g[0]
            followers = g[1:]
            off_f = [x for x in followers if x in off]
            if owner not in off and off_f:
                res_owner_off_follower.append(dict(owner=owner, offloaded_followers=off_f))
            if owner in off and any(x not in off for x in followers):
                cross_tier_groups.append(dict(owner=owner, resident_followers=[x for x in followers if x not in off]))
        return dict(
            S=self.active_count(),
            resident_owners=sorted(set(GLM53_OWNERS) - off),
            offloaded_owners=sorted(set(GLM53_OWNERS) & off),
            singleton_owners_offloaded=[o for o in (0, 1) if o in off],
            final_three_layers_offloaded=[l for l in (75, 76, 77) if l in off],
            resident_owner_with_offloaded_followers=res_owner_off_follower,
            cross_tier_owner_offloaded_before_all_followers=cross_tier_groups,
        )

    def step_demand(self, free_blocks: int, deficit_blocks: int, *, verified_host_callback=None) -> tuple[int, str]:
        """Advance or recover tier monotonically with dwell hysteresis and verified-host gate."""
        if deficit_blocks > 0 and self.tier_index + 1 < len(self.tiers):
            new_idx = self.tier_index + 1
            new_layers = tuple(sorted(self.layer_order[self.tiers[self.tier_index]:self.tiers[new_idx]]))
            if callable(verified_host_callback):
                verified_host_callback(new_layers)
            self.tier_index = new_idx
            self.epoch += 1
            self.steps_below_low = 0
            return self.active_count(), "scale_up"
        if deficit_blocks == 0 and free_blocks >= self.low_watermark_blocks and self.tier_index > 0:
            self.steps_below_low += 1
            if self.steps_below_low >= self.dwell_steps:
                self.tier_index -= 1
                self.epoch += 1
                self.steps_below_low = 0
                return self.active_count(), "scale_down"
            return self.active_count(), "dwell"
        self.steps_below_low = 0
        return self.active_count(), "steady"

    def receipt(self) -> dict:
        payload = dict(
            schema="glm53-dynamic-policy-v1",
            layers=GLM53_LAYERS,
            tiers=list(self.tiers),
            layer_order=list(self.layer_order),
        )
        sha = sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
        return {**payload, "policy_sha256": sha, "epoch": self.epoch, "active_S": self.active_count()}


GLM53_OWNERS = (0, 1, 2, *range(6, 78, 4))


class GlmGearPolicy:
    """Monotonic gear controller over explicit tier boundaries."""

    def __init__(self, *, tiers, layer_order, group_size=1, dwell_steps=16, low_watermark_blocks=128, reserve_blocks=32):
        self.tiers = tuple(tiers)
        self.layer_order = tuple(layer_order)
        if type(group_size) is not int or not 1 <= group_size <= 4:
            raise ValueError("group_size must be 1..4")
        self.group_size = group_size
        if (len(self.layer_order) != 78 or sorted(self.layer_order) != list(range(78))):
            raise ValueError("layer_order must be a 78-layer permutation")
        if (len(self.tiers) < 2 or self.tiers[0] < 1 or any(a >= b for a, b in zip(self.tiers, self.tiers[1:]))
                or self.tiers[-1] > 78):
            raise ValueError("invalid gear tier boundaries")
        if dwell_steps < 1 or low_watermark_blocks < 0 or reserve_blocks < 0:
            raise ValueError("invalid gear hysteresis")
        self.dwell_steps = dwell_steps
        self.low_watermark_blocks = low_watermark_blocks
        self.reserve_blocks = reserve_blocks
        self.index = 0
        self.epoch = 0
        self.low_steps = 0

    @property
    def active_layers(self):
        return self.tiers[self.index]

    @property
    def tranches(self):
        order = self.layer_order
        size = self.group_size
        return tuple(frozenset(order[start:start + size]) for start in range(0, 78, size))

    def gear_layers(self):
        return tuple(sorted(self.layer_order[:self.active_layers]))

    def offload_layers(self):
        return self.gear_layers()

    def step(self, *, deficit_blocks, free_blocks):
        if deficit_blocks > 0 and self.index + 1 < len(self.tiers) - 1:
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

    def snapshot(self):
        return dict(tier_index=self.index, S=self.active_layers, epoch=self.epoch,
                    offload_layers=list(self.offload_layers()), tiers=list(self.tiers))
