"""CPU policy for allocator-driven GLM-5.3 tier transitions.

Tier i offloads the first ``tiers[i]`` layers of the frozen order. Tranche t is
the layer set added between tier t and tier t + 1, so tranches can differ in
size. One scheduler owns this state and commits only after migration verifies.
"""
from dataclasses import dataclass


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Pressure:
    """Quantities share one allocator block unit and are indexed by tranche.

    A reclaim value counts blocks released by unloading the tranche. Activation
    counts the hot blocks needed before old backing is released, peak the part
    that must already be free. Restore counts destination blocks of a tranche.
    """

    free_blocks: int
    required_blocks: int
    reclaimable_blocks_by_tranche: tuple[int, ...]
    restore_blocks_by_tranche: tuple[int, ...]
    pending_transfer: bool = False
    hot_activation_blocks_by_tranche: tuple[int, ...] | None = None
    hot_activation_peak_by_tranche: tuple[int, ...] | None = None

    def __post_init__(self):
        _nonnegative(self.free_blocks, "free_blocks")
        _nonnegative(self.required_blocks, "required_blocks")
        if type(self.pending_transfer) is not bool:
            raise ValueError("pending_transfer must be boolean")
        count = len(self.reclaimable_blocks_by_tranche)
        for name in ("reclaimable_blocks_by_tranche", "restore_blocks_by_tranche",
                     "hot_activation_blocks_by_tranche", "hot_activation_peak_by_tranche"):
            raw = getattr(self, name)
            if name == "hot_activation_peak_by_tranche" and raw is None:
                raw = self.hot_activation_blocks_by_tranche
            values = (0,) * count if raw is None else tuple(raw)
            if len(values) != count:
                raise ValueError(f"{name} must contain {count} counts")
            for value in values:
                _nonnegative(value, name)
            object.__setattr__(self, name, values)
        if any(peak > cost for peak, cost in zip(self.hot_activation_peak_by_tranche,
                                                 self.hot_activation_blocks_by_tranche)):
            raise ValueError("hot activation peak cannot exceed total activation cost")


@dataclass(frozen=True)
class Decision:
    reason: str
    tier: int
    target: int
    offload_layers: tuple[int, ...]
    epoch: int | None = None
    projected_fit_tier: int | None = None


class TierPolicy:
    """Up by at most ``max_up_tiers`` frozen tiers on deficit, down one tier after dwell."""

    def __init__(self, layer_order, tiers, *, initial_tier=0, max_up_tiers=2, reserve_blocks=0,
                 low_watermark_blocks=0, dwell_steps=3):
        order, tiers = tuple(layer_order), tuple(tiers)
        if (any(type(layer) is not int for layer in order) or sorted(order) != list(range(len(order)))
                or not tiers or any(type(v) is not int for v in tiers) or tiers[0] != 0
                or tiers[-1] != len(order) or any(a >= b for a, b in zip(tiers, tiers[1:]))):
            raise ValueError("tiers must partition a complete layer order from S0 to all layers")
        if type(initial_tier) is not int or not 0 <= initial_tier < len(tiers):
            raise ValueError("initial_tier must name a frozen tier")
        if type(max_up_tiers) is not int or max_up_tiers not in (1, 2):
            raise ValueError("max_up_tiers must be 1 or 2")
        _nonnegative(reserve_blocks, "reserve_blocks")
        _nonnegative(low_watermark_blocks, "low_watermark_blocks")
        _nonnegative(dwell_steps, "dwell_steps")
        if not dwell_steps:
            raise ValueError("dwell_steps must be positive")
        self._layer_order = order
        self._tiers = tiers
        self._max_up = max_up_tiers
        self._tier = initial_tier
        self._epoch = 0
        self._last_proposed_epoch = 0
        self._pending = None
        self._low_steps = 0
        self.reserve_blocks = reserve_blocks
        self.low_watermark_blocks = low_watermark_blocks
        self.dwell_steps = dwell_steps

    @property
    def layer_order(self):
        return self._layer_order

    @property
    def tiers(self):
        return self._tiers

    @property
    def tranches(self):
        return len(self._tiers) - 1

    @property
    def tier(self):
        return self._tier

    @property
    def active_layers(self):
        return self._tiers[self._tier]

    @property
    def epoch(self):
        return self._epoch

    @property
    def pending(self):
        return self._pending

    def tranche_layers(self, tranche):
        return self._layer_order[self._tiers[tranche]:self._tiers[tranche + 1]]

    def offload_layers(self, tier=None):
        return tuple(sorted(self._layer_order[:self._tiers[self._tier if tier is None else tier]]))

    def reset_restore_dwell(self):
        """Any real allocation pressure ends the consecutive low-pressure run."""
        self._low_steps = 0

    def _decision(self, reason, tier, *, epoch=None, fit=None):
        return Decision(reason, tier, self._tiers[tier], self.offload_layers(tier), epoch, fit)

    def _propose(self, reason, tier, *, fit=None):
        self._low_steps = 0
        self._last_proposed_epoch += 1
        self._pending = self._decision(reason, tier, epoch=self._last_proposed_epoch, fit=fit)
        return self._pending

    def hold(self):
        """Decision for a same-layout control that never changes tier."""
        return self._decision("tier_held", self._tier)

    def force(self, tier, reason="forced_plan"):
        """Propose one frozen tier from the controlled closed-loop plan."""
        if self._pending is not None:
            raise ValueError("a forced tier requires no pending proposal")
        if type(tier) is not int or not 0 <= tier < len(self._tiers) or tier == self._tier:
            raise ValueError("forced tier must be a different frozen tier")
        if tier < self._tier - 1:
            raise ValueError("restoration moves down one tier at a time")
        return self._propose(reason, tier)

    def propose(self, pressure):
        if len(pressure.reclaimable_blocks_by_tranche) != self.tranches:
            raise ValueError("allocator tranche counts must match the frozen tiers")
        current = self._tier
        if self._pending is not None:
            return self._decision("proposal_pending", current)
        if pressure.pending_transfer:
            self._low_steps = 0
            return self._decision("transfer_pending", current)
        free = pressure.free_blocks
        # A fixed reserve is restoration hysteresis, not a measured future
        # allocation. It must not buy another tier.
        needed = pressure.required_blocks
        if needed == 0 and free < self.reserve_blocks:
            self._low_steps = 0
            return self._decision("reserve_shortfall_without_demand", current)
        if free < needed:
            self._low_steps = 0
            if current == self.tranches:
                return self._decision("at_maximum", current)
            projected, fit, reachable = free, None, current
            for tranche in range(current, self.tranches):
                cost = pressure.hot_activation_blocks_by_tranche[tranche]
                if projected < pressure.hot_activation_peak_by_tranche[tranche]:
                    break
                net = pressure.reclaimable_blocks_by_tranche[tranche] - cost
                if net <= 0:
                    break
                projected += net
                reachable = tranche + 1
                if projected >= needed:
                    fit = reachable
                    break
            if reachable == current:
                return self._decision("no_feasible_reclaim", current)
            return self._propose("allocator_pressure", min(reachable, current + self._max_up), fit=fit)
        if not current:
            self._low_steps = 0
            return self._decision("at_minimum", current)
        spare = free - needed - self.reserve_blocks
        if spare < self.low_watermark_blocks:
            self._low_steps = 0
            return self._decision("above_low_watermark", current)
        # Keep the low-pressure margin after allocating the restored pages.
        if spare - pressure.restore_blocks_by_tranche[current - 1] < self.low_watermark_blocks:
            self._low_steps = 0
            return self._decision("restore_capacity_unavailable", current)
        self._low_steps += 1
        if self._low_steps < self.dwell_steps:
            return self._decision("restore_dwell", current)
        return self._propose("pressure_relieved", current - 1)

    def _require_proposal(self, epoch):
        if type(epoch) is not int or self._pending is None or self._pending.epoch != epoch:
            raise ValueError("transition epoch does not match the pending proposal")

    def commit(self, epoch, *, migration_complete):
        self._require_proposal(epoch)
        if migration_complete is not True:
            raise ValueError("transition requires verified migration before commit")
        decision = self._pending
        self._tier = decision.tier
        self._epoch = epoch
        self._pending = None
        return decision

    def abort(self, epoch):
        self._require_proposal(epoch)
        self._pending = None
