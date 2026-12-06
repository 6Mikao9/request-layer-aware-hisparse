"""GLM-5.3 dynamic tranche planning (fork step 1).

Pure-CPU planning layer shared by the future repack/coordinator code. A
dynamic gear owns a physical GPU slab sized for the maximum resident set; the
gear only changes which tranche pages are resident and which are restored from
the host source.
"""
from dataclasses import dataclass

LAYERS = 78
OWNERS = (0, 1, 2, *range(6, 78, 4))


@dataclass(frozen=True)
class Tranche:
    owner: int
    layers: tuple[int, ...]

    def __post_init__(self):
        if not self.layers or any(l not in self.layers for l in self.layers):
            raise ValueError("empty tranche")
        if self.owner not in self.layers:
            raise ValueError("tranche must contain its logical owner")


def owner_of(layer, owners=OWNERS):
    if layer not in owners:
        raise ValueError(f"layer {layer} is not a logical owner")
    return layer


def layer_owner(layer, indexer_types):
    """Map every physical layer to its logical owner using indexer types."""
    if len(indexer_types) != LAYERS:
        raise ValueError("indexer_types must cover 78 layers")
    owners = []
    for layer, kind in enumerate(indexer_types):
        if kind == "full":
            owners.append(layer)
        elif kind == "shared" and owners:
            owners.append(owners[-1])
        else:
            raise ValueError(f"invalid indexer type at layer {layer}: {kind}")
    return tuple(owners)


def plan_tranches(indexer_types, layer_order=None):
    if len(indexer_types) != LAYERS or any(t not in ("full", "shared") for t in indexer_types):
        raise ValueError("indexer_types must be 78 entries of full/shared")
    owners = []
    for layer, kind in enumerate(indexer_types):
        if kind == "full":
            owners.append(layer)
        else:
            if not owners:
                raise ValueError("first layer cannot share an index")
            owners.append(owners[-1])
    order = tuple(range(LAYERS)) if layer_order is None else tuple(layer_order)
    if sorted(order) != list(range(LAYERS)):
        raise ValueError("layer_order must be a permutation of 78 layers")
    units = {}
    for layer in order:
        units.setdefault(owners[layer], []).append(layer)
    return tuple(Tranche(owner, tuple(layers)) for owner, layers in units.items())


def gear_deltas(tiers, layer_order):
    """Return the layer set added by each gear step, in order."""
    tiers = tuple(tiers)
    if len(tiers) < 2 or tiers[0] != 0 or any(a >= b for a, b in zip(tiers, tiers[1:])) or tiers[-1] > LAYERS:
        raise ValueError("invalid gear boundaries")
    if sorted(layer_order) != list(range(LAYERS)):
        raise ValueError("layer_order must be a 78-layer permutation")
    return tuple(tuple(layer_order[a:b]) for a, b in zip(tiers, tiers[1:]))


def minimum_tier_for_resident_layers(resident_layers, index_page_bytes, main_page_bytes):
    """Smallest offload S that keeps the resident set inside one GPU slab.

    The GPU slab is sized by the index page budget; a resident layer consumes
    one main page. This mirrors the native GLM packing rule.
    """
    if resident_layers < 0 or resident_layers > LAYERS:
        raise ValueError("resident layer count out of range")
    if index_page_bytes <= 0 or main_page_bytes <= 0:
        raise ValueError("page budgets must be positive")
    per_block = LAYERS * main_page_bytes
    if per_block <= index_page_bytes:
        return 0
    if resident_layers * main_page_bytes > index_page_bytes:
        raise ValueError("resident set exceeds the fixed GPU slab")
    return LAYERS - resident_layers


def validate_gears_against_budget(tiers, index_page_bytes, main_page_bytes):
    """A dynamic plan can only start at the smallest feasible residency."""
    if not tiers or tiers[0] != 0:
        raise ValueError("tiers must start at 0")
    feasible = []
    for S in tiers[1:]:
        resident = LAYERS - S
        try:
            minimum_tier_for_resident_layers(resident, index_page_bytes, main_page_bytes)
        except ValueError:
            return feasible, S
        feasible.append(S)
    return feasible, None
