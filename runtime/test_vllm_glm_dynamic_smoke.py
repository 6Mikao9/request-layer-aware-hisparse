from collections import defaultdict
from types import SimpleNamespace

from runtime.vllm_glm_dynamic_coordinator import install_manager_hooks, make_coordinator_class

LAYERS = 78


class Pool:
    def __init__(self, count):
        self.free = count
        self.next_id = 1

    def get_num_free_blocks(self):
        return self.free

    def get_new_blocks(self, count):
        assert 0 <= count <= self.free
        self.free -= count
        blocks = [SimpleNamespace(block_id=i, ref_cnt=1, is_null=False)
                  for i in range(self.next_id, self.next_id + count)]
        self.next_id += count
        return blocks

    def free_blocks(self, blocks):
        for block in blocks:
            block.ref_cnt -= 1
            self.free += block.ref_cnt == 0

    def touch(self, blocks):
        for block in blocks:
            block.ref_cnt += 1


class Resident:
    def __init__(self, pool):
        self.req_to_blocks = defaultdict(list)
        self.block_pool = pool
        self.block_size = 64
        self._null_block = SimpleNamespace(is_null=True)
        self._record_new_block_ids = False

    def get_num_host_import_blocks_to_allocate(self, *args):
        return 1

    def allocate_host_import_blocks(self, *args):
        raise AssertionError("protected import should not use the tail-only path")

    def reclaimable_pages(self):
        return {(rid, page) for rid, blocks in self.req_to_blocks.items()
                for page, block in enumerate(blocks[:-2]) if not block.is_null}

    def get_resident_page(self, rid, page):
        blocks = self.req_to_blocks[rid]
        return blocks[page] if page < len(blocks) and not blocks[page].is_null else None

    def release_resident_page(self, rid, page, *, expected_block=None):
        block = self.get_resident_page(rid, page)
        if expected_block is not None and block is not expected_block:
            return None
        self.req_to_blocks[rid][page] = self._null_block
        self.block_pool.free_blocks([block])
        return block

    def adopt_resident_page(self, rid, page, block):
        assert self.req_to_blocks[rid][page].is_null
        self.req_to_blocks[rid][page] = block
        return True


class Hot:
    blocks_per_request = 1

    def __init__(self, pool):
        self.block_pool = pool
        self.req_to_blocks = defaultdict(list)
        self.hot_required = set()

    def require_hot(self, rid):
        self.hot_required.add(rid)

    def get_num_required_blocks(self, rid):
        return int(not self.has_hot(rid))

    get_num_blocks_to_allocate = get_num_host_import_blocks_to_allocate = get_num_required_blocks

    def allocate_new_blocks(self, rid, *_):
        if rid in self.hot_required and not self.has_hot(rid):
            self.req_to_blocks[rid].extend(self.block_pool.get_new_blocks(1))

    def activate_hot(self, rid):
        self.require_hot(rid)
        self.allocate_new_blocks(rid)

    def has_hot(self, rid):
        return len(self.req_to_blocks.get(rid, ())) == 1

    def pop_blocks_for_free(self, rid):
        self.hot_required.discard(rid)
        return self.req_to_blocks.pop(rid, [])


class Base:
    def __init__(self, config, managers, _):
        self.managers = managers
        self.resident_managers = tuple(m for m in managers if isinstance(m, Resident))
        self.hot_managers = tuple(m for m in managers if isinstance(m, Hot))
        self.host_manager = managers[-1]
        self.block_pool_id = 0
        self.pages_per_host_block = 1
        self.request_states = {}
        self.pending_spills = {}
        self.spills_to_send = []
        self.next_spill_id = 0
        self.max_spill_pages = 100
        self.block_table_updates = set()
        self._shadow_gpu_to_host = {}

    def _get_request_state(self, rid):
        return self.request_states.setdefault(
            rid, SimpleNamespace(valid_pages=set(), pending_pages={}))

    def _plan_spill(self, rid, page, *, release_after, after_forward):
        state = self._get_request_state(rid)
        transfer = self.next_spill_id
        self.next_spill_id += 1
        state.pending_pages[page] = transfer
        self.pending_spills[transfer] = SimpleNamespace(
            release_after=False, rid=rid, page=page, state=state)
        self.spills_to_send.append(transfer)
        return True

    def update_spills(self, enqueued, completed):
        for transfer, count in completed.items():
            if count == 2:
                pending = self.pending_spills.pop(transfer)
                if self.request_states.get(pending.rid) is pending.state:
                    pending.state.valid_pages.add(pending.page)
                    pending.state.pending_pages.pop(pending.page)

    def build_offload_command(self):
        command = SimpleNamespace(page_transfers=self.spills_to_send)
        self.spills_to_send = []
        return command

    def has_pending_work(self):
        return bool(self.pending_spills)

    def has_pending_reclamation(self):
        return False

    def free(self, rid):
        self.request_states.pop(rid, None)


def make_coordinator(**options):
    pool = Pool(400)
    host = SimpleNamespace(block_pool=Pool(400), req_to_blocks={})
    residents = [Resident(pool) for _ in range(LAYERS)]
    hot = [Hot(pool) for _ in range(LAYERS)]
    groups = [SimpleNamespace(layer_names=[f"model.layers.{layer}.self_attn.attn.hisparse_resident"])
              for layer in range(LAYERS)]
    groups += [SimpleNamespace(layer_names=[f"model.layers.{layer}.self_attn.attn.hisparse_hot"])
               for layer in range(LAYERS)]
    groups.append(SimpleNamespace(layer_names=[]))
    cfg = SimpleNamespace(kv_cache_groups=groups)
    install_manager_hooks(SimpleNamespace(HiSparseResidentManager=Resident, HiSparseHotManager=Hot))
    settings = dict(layer_order=list(range(LAYERS)), tp_size=8, group_size=1,
                    max_up_tranches=1, dwell_steps=1, initial_layers=12,
                    reserve_blocks=0, low_watermark_blocks=0,
                    tiers=list(range(12, LAYERS)))
    settings.update(options)
    cls = make_coordinator_class(Base, settings)
    owner = cls(cfg, (*residents, *hot, host), 1000)
    return owner


def test_construction_binds_every_layer():
    owner = make_coordinator(initial_layers=12)
    assert len(owner._resident) == LAYERS
    assert len(owner._hot) == LAYERS
    assert len(owner.route_layers) == 12
    assert owner.policy.active_layers == 12
    assert owner.group_offloaded(0) is True
    assert owner.group_offloaded(LAYERS - 1) is False
    assert owner.needs_drain is False


def test_barrier_without_pending_is_noop():
    owner = make_coordinator(initial_layers=12)
    owner.set_inflight_batches(0)
    owner.process_transition_at_barrier()
    assert owner.policy.active_layers == 12
    assert not owner.needs_drain



def test_policy_growth_and_restore():
    from runtime.vllm_glm_dynamic_engine_policy import DynamicPolicy, Pressure
    policy = DynamicPolicy(list(range(LAYERS)), group_size=1, initial_layers=12,
                            max_up_tranches=1, dwell_steps=1, reserve_blocks=0,
                            low_watermark_blocks=0)
    pressure = Pressure(free_blocks=0, required_blocks=4,
                        reclaimable_blocks_by_tranche=tuple(10 for _ in range(LAYERS)),
                        restore_blocks_by_tranche=tuple(0 for _ in range(LAYERS)),
                        hot_activation_blocks_by_tranche=tuple(0 for _ in range(LAYERS)),
                        hot_activation_peak_by_tranche=tuple(0 for _ in range(LAYERS)))
    decision = policy.propose(pressure)
    assert decision.reason == "allocator_pressure", decision
    assert decision.target == 13, decision
    policy.commit(decision.epoch, migration_complete=True)
    assert policy.active_layers == 13
    relieved = Pressure(free_blocks=100, required_blocks=0,
                        reclaimable_blocks_by_tranche=tuple(10 for _ in range(LAYERS)),
                        restore_blocks_by_tranche=tuple(0 for _ in range(LAYERS)),
                        hot_activation_blocks_by_tranche=tuple(0 for _ in range(LAYERS)),
                        hot_activation_peak_by_tranche=tuple(0 for _ in range(LAYERS)))
    down = policy.propose(relieved)
    assert down.reason == "pressure_relieved", down
    assert down.target == 12, down
    policy.commit(down.epoch, migration_complete=True)
    assert policy.active_layers == 12



def test_allocator_reclaim_path_is_exercised():
    owner = make_coordinator(initial_layers=12)
    owner.set_inflight_batches(0)
    reclaimed = owner.reclaim_resident_blocks(0, 3)
    assert reclaimed == 0
    # No request pages exist yet, so the coordinator must leave the route
    # committed and simply record/observe pressure without raising.
    assert owner.policy.active_layers == 12



def test_pressure_growth_releases_one_tranche():
    owner = make_coordinator(initial_layers=12)
    managers = [manager for manager in owner.managers if isinstance(manager, Resident)]
    hots = [manager for manager in owner.managers if isinstance(manager, Hot)]
    pool = managers[0].block_pool
    for manager in managers:
        manager.req_to_blocks["a"].extend(pool.get_new_blocks(4))
    for manager in hots[12:]:
        manager.activate_hot("a")
    state = owner._get_request_state("a")
    state.valid_pages.update(range(4))
    owner.host_manager.req_to_blocks["a"] = owner.host_manager.block_pool.get_new_blocks(8)
    owner.set_inflight_batches(0)
    free = owner.pool_free() if hasattr(owner, "pool_free") else manager.block_pool.get_num_free_blocks()
    before = owner.policy.active_layers
    owner.observe_pressure(free + 2)
    # With idle engine and all residency already allocated, growth is expected
    # to reclaim a tranche synchronously inside observe_pressure.
    assert owner.policy.pending is None
    assert owner.policy.active_layers == before + 1, (owner.policy.active_layers, before)
    owner.set_inflight_batches(0)
    owner.process_transition_at_barrier()
    assert owner.policy.active_layers == before + 1, (owner.policy.active_layers, before)



def test_pressure_restore_adopts_host_pages():
    owner = make_coordinator(initial_layers=12)
    managers = [manager for manager in owner.managers if isinstance(manager, Resident)]
    hots = [manager for manager in owner.managers if isinstance(manager, Hot)]
    pool = managers[0].block_pool
    for manager in managers:
        manager.req_to_blocks["a"].extend(pool.get_new_blocks(4))
    for manager in hots:
        manager.activate_hot("a")
    state = owner._get_request_state("a")
    state.valid_pages.update(range(4))
    owner.host_manager.req_to_blocks["a"] = owner.host_manager.block_pool.get_new_blocks(8)
    tranche = 11
    manager = managers[tranche]
    for page in (1, 2, 3):
        manager.release_resident_page("a", page)
    owner.set_inflight_batches(0)
    proposal = owner.observe_pressure(0)
    assert proposal.target == 11, proposal
    assert owner.policy.active_layers == 12
    assert owner._restore_to_send, "restore commands must be pending"
    dispatch = owner.build_offload_command()
    transfers = [command.transfer_id for command in dispatch.restore_pages]
    for transfer in transfers:
        owner.update_restores({transfer: 8}, world_size=8)
    owner._maybe_finish_restore()
    assert owner.policy.active_layers == 11, owner.policy.active_layers
    assert all(not manager.req_to_blocks["a"][page].is_null for page in (1, 2, 3))



def test_forced_smoke_switch():
    import os
    owner = make_coordinator(initial_layers=12)
    managers = [manager for manager in owner.managers if isinstance(manager, Resident)]
    hots = [manager for manager in owner.managers if isinstance(manager, Hot)]
    pool = managers[0].block_pool
    for manager in managers:
        manager.req_to_blocks["a"].extend(pool.get_new_blocks(4))
    for manager in hots[12:]:
        manager.activate_hot("a")
    state = owner._get_request_state("a")
    state.valid_pages.update(range(4))
    owner.host_manager.req_to_blocks["a"] = owner.host_manager.block_pool.get_new_blocks(8)
    os.environ["VLLM_GLM_DYNAMIC_SMOKE_TARGET"] = "13"
    try:
        owner.set_inflight_batches(0)
        owner.process_transition_at_barrier()
    finally:
        os.environ.pop("VLLM_GLM_DYNAMIC_SMOKE_TARGET", None)
    assert owner.policy.active_layers == 13, owner.policy.active_layers
