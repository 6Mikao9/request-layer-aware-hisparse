"""GLM-5.3 dynamic group/slab planner (fork step 2, CPU only).

Mirrors the MiniMax dynamic layout at the level of *what groups must exist*:
one host source for every physical layer, one native index group, one resident
unit per logical owner, and one hot unit per logical owner. The GPU slab stride
is fixed by the minimum-offload gear; gears only change which owner units are
resident and which pages are restored from the host source.
"""
from dataclasses import dataclass

LAYERS = 78
OWNERS = (0, 1, 2, *range(6, 78, 4))
MAIN_PAGE = 64 * 1152
INDEX_PAGE = 64 * 132


@dataclass(frozen=True)
class GroupPlan:
    kind: str
    role: str
    page_bytes: int
    layers: tuple[int, ...]

    def __post_init__(self):
        if self.page_bytes <= 0 or not self.layers:
            raise ValueError("group needs positive page and layers")


@dataclass(frozen=True)
class SlabPlan:
    groups: tuple[GroupPlan, ...]
    stride_bytes: int
    gpu_blocks: int
    resident_min_layers: int
    max_offload: int
    receipt: dict


def owner_units(layer_order):
    units = {owner: [] for owner in OWNERS}
    for layer in layer_order:
        owner = max(o for o in OWNERS if o <= layer)
        units[owner].append(layer)
    return {owner: tuple(sorted(layers)) for owner, layers in units.items() if layers}


def plan_groups(layer_order, tiers, *, gpu_budget, index_groups=len(OWNERS),
                main_page=MAIN_PAGE, index_page=INDEX_PAGE):
    order = tuple(layer_order)
    tiers = tuple(tiers)
    if sorted(order) != list(range(LAYERS)):
        raise ValueError("layer_order must be a 78-layer permutation")
    if not tiers or tiers[0] != 0 or tiers[-1] >= LAYERS:
        raise ValueError("tiers must start at 0 and end below 78")
    if gpu_budget <= 0 or index_groups != len(OWNERS):
        raise ValueError("invalid slab budget or index group count")
    units = owner_units(order)
    if set(units) != set(OWNERS):
        raise ValueError("every logical owner must own at least one layer")
    max_resident = LAYERS - tiers[0]
    if max_resident <= 0:
        raise ValueError("first gear offloads every layer")
    resident_units = units
    groups = [GroupPlan("source", "hisparse_source", LAYERS * main_page, tuple(range(LAYERS)))]
    groups.append(GroupPlan("index", "hisparse_indexer", index_groups * index_page, OWNERS))
    for owner in OWNERS:
        layers = units[owner]
        groups.append(GroupPlan("resident", "hisparse_resident", len(layers) * main_page, layers))
    for owner in OWNERS:
        layers = units[owner]
        groups.append(GroupPlan("hot", "hisparse_hot", len(layers) * main_page, layers))
    stride = sum(g.page_bytes for g in groups if g.kind in ("index", "resident", "hot"))
    blocks = gpu_budget // stride
    if blocks < 1:
        return SlabPlan(tuple(groups), stride, 0, max_resident, tiers[-1],
                        dict(feasible=False, gpu_budget=gpu_budget, stride_bytes=stride,
                             reason="no GPU block fits the dynamic slab"))
    receipt = dict(objective="glm53-dynamic-slab-v1", layer_count=LAYERS, tiers=list(tiers),
                   first_gear_offload=tiers[0], max_resident_layers=max_resident,
                   resident_min_layers=max_resident, max_offload=tiers[-1],
                   owner_units={str(o): list(v) for o, v in units.items()},
                   groups=[dict(kind=g.kind, role=g.role, page_bytes=g.page_bytes,
                                layers=list(g.layers)) for g in groups],
                   stride_bytes=stride, gpu_blocks=blocks, gpu_budget=gpu_budget,
                   host_pages_min=LAYERS, feasible=True)
    return SlabPlan(tuple(groups), stride, blocks, max_resident, tiers[-1], receipt)


def validate_gear_tiers(tiers, layer_order, *, gpu_budget, main_page=MAIN_PAGE, index_page=INDEX_PAGE):
    plan = plan_groups(layer_order, tiers, gpu_budget=gpu_budget,
                       main_page=main_page, index_page=index_page)
    if not plan.receipt["feasible"]:
        raise ValueError(plan.receipt.get("reason", "dynamic slab infeasible"))
    return plan
