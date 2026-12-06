"""CPU policy for allocator-driven GLM-5.3 layer transitions (fork)."""

from dataclasses import dataclass


LAYERS = 78
GROUP_SIZES = (1, 2, 3, 4)


def _nonnegative(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Pressure:
    """All quantities are measured in the same allocator block unit.

    Arrays are indexed by tranche in the fixed layer order. A reclaim value
    counts blocks released by unloading the tranche. Activation and restore
    count the additional blocks needed before releasing old backing.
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
        if count not in {LAYERS // size for size in GROUP_SIZES} and count != LAYERS:
            raise ValueError("expected allocator counts for the configured tranche width")
        for name in ("reclaimable_blocks_by_tranche", "restore_blocks_by_tranche",
                     "hot_activation_blocks_by_tranche", "hot_activation_peak_by_tranche"):
            raw = getattr(self, name)
            if name == "hot_activation_peak_by_tranche" and raw is None:
                raw = self.hot_activation_blocks_by_tranche
            values = (0,) * count if name == "hot_activation_blocks_by_tranche" and raw is None else tuple(raw)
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
    target: int
    offload_layers: tuple[int, ...]
    epoch: int | None = None
    projected_fit_target: int | None = None


class DynamicPolicy:
    """One scheduler owns this state and commits only after all ranks verify.

    A multi-tranche migration must process the tranches in layer order so the
    reclaim from each tranche is available before activating the next. Only the
    final target is published, and abort requires restoring the previous layout.
    """

    def __init__(self, layer_order, *, group_size=5, max_up_tranches=2, initial_layers=0,
                 reserve_blocks=0, low_watermark_blocks=0, dwell_steps=3):
        order = tuple(layer_order)
        if (len(order) != LAYERS or any(type(layer) is not int for layer in order)
                or set(order) != set(range(LAYERS))):
            raise ValueError("layer_order must be a permutation of all 78 physical layers")
        if type(group_size) is not int or group_size not in GROUP_SIZES:
            raise ValueError("group_size must be 1..4 for GLM")
        tranches = LAYERS // group_size
        if type(max_up_tranches) is not int or max_up_tranches not in (1, 2):
            raise ValueError("max_up_tranches must be 1 or 2")
        if type(initial_layers) is not int or initial_layers not in range(0, LAYERS + 1, group_size):
            raise ValueError("initial_layers must align to the configured group size")
        _nonnegative(reserve_blocks, "reserve_blocks")
        _nonnegative(low_watermark_blocks, "low_watermark_blocks")
        _nonnegative(dwell_steps, "dwell_steps")
        if not dwell_steps:
            raise ValueError("dwell_steps must be positive")
        self._layer_order = order
        self._group_size = group_size
        self._tranches = tranches
        self._max_up_tranches = max_up_tranches
        self._active_layers = initial_layers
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
    def group_size(self):
        return self._group_size

    @property
    def active_layers(self):
        return self._active_layers

    @property
    def epoch(self):
        return self._epoch

    @property
    def pending(self):
        return self._pending

    def reset_restore_dwell(self):
        """Any real allocation pressure ends the consecutive low-pressure run."""
        self._low_steps = 0

    def _decision(self, reason, target, *, epoch=None, fit=None):
        return Decision(reason, target, tuple(sorted(self.layer_order[:target])), epoch, fit)

    def _propose(self, reason, target, *, fit=None):
        self._low_steps = 0
        self._last_proposed_epoch += 1
        self._pending = self._decision(reason, target, epoch=self._last_proposed_epoch, fit=fit)
        return self._pending

    def propose(self, pressure):
        if len(pressure.reclaimable_blocks_by_tranche) != self._tranches:
            raise ValueError("allocator tranche counts must match group_size")
        current = self.active_layers
        if self.pending is not None:
            return self._decision("proposal_pending", current)
        if pressure.pending_transfer:
            self._low_steps = 0
            return self._decision("transfer_pending", current)

        free = pressure.free_blocks
        # A fixed reserve is restoration hysteresis, not a measured future
        # allocation. It must not buy an extra five-layer hot group.
        needed = pressure.required_blocks
        tranche = current // self.group_size
        if needed == 0 and free < self.reserve_blocks:
            self._low_steps = 0
            return self._decision("reserve_shortfall_without_demand", current)
        if free < needed:
            self._low_steps = 0
            if tranche == self._tranches:
                return self._decision("at_maximum", current)
            projected = free
            fit = None
            reachable = tranche
            for index in range(tranche, self._tranches):
                cost = pressure.hot_activation_blocks_by_tranche[index]
                if projected < pressure.hot_activation_peak_by_tranche[index]:
                    break
                net = pressure.reclaimable_blocks_by_tranche[index] - cost
                if net <= 0:
                    break
                projected += net
                reachable = index + 1
                if projected >= needed:
                    fit = reachable * self.group_size
                    break
            if reachable == tranche:
                return self._decision("no_feasible_reclaim", current)
            target = min(reachable, tranche + self._max_up_tranches) * self.group_size
            return self._propose("allocator_pressure", target, fit=fit)

        if not tranche:
            self._low_steps = 0
            return self._decision("at_minimum", current)
        spare = free - needed - self.reserve_blocks
        if spare < self.low_watermark_blocks:
            self._low_steps = 0
            return self._decision("above_low_watermark", current)
        restore = pressure.restore_blocks_by_tranche[tranche - 1]
        # Keep the low-pressure margin AFTER allocating restored pages. Merely
        # testing max(restore, watermark) lets one restore consume the margin
        # and immediately force another expansion on the next allocation.
        if spare - restore < self.low_watermark_blocks:
            self._low_steps = 0
            return self._decision("restore_capacity_unavailable", current)
        self._low_steps += 1
        if self._low_steps < self.dwell_steps:
            return self._decision("restore_dwell", current)
        return self._propose("pressure_relieved", current - self.group_size)

    def _require_proposal(self, epoch):
        if type(epoch) is not int or self.pending is None or self.pending.epoch != epoch:
            raise ValueError("transition epoch does not match the pending proposal")

    def commit(self, epoch, *, migration_complete):
        self._require_proposal(epoch)
        if migration_complete is not True:
            raise ValueError("transition requires verified migration before commit")
        decision = self.pending
        self._active_layers = decision.target
        self._epoch = epoch
        self._pending = None
        return decision

    def abort(self, epoch):
        self._require_proposal(epoch)
        self._pending = None
