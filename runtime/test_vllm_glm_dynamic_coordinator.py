from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from runtime import vllm_glm_dynamic_coordinator as dc
from runtime import vllm_glm_dynamic_manifest as dm
from runtime.test_vllm_glm_dynamic_manifest import checkpoint
from runtime.vllm_glm_dynamic_transfer import restore_failure_marker

LAYERS = 78
TP = 8
HOT_BLOCKS = 2


class Pool:
    def __init__(self, count):
        self.free = count
        self.next_id = 1

    def get_num_free_blocks(self):
        return self.free

    def get_new_blocks(self, count):
        if not 0 <= count <= self.free:
            raise ValueError("pool exhausted")
        self.free -= count
        blocks = [NS(block_id=i, ref_cnt=1, is_null=False) for i in range(self.next_id, self.next_id + count)]
        self.next_id += count
        return blocks

    def free_blocks(self, blocks):
        for block in blocks:
            block.ref_cnt -= 1
            self.free += block.ref_cnt == 0

    def touch(self, blocks):
        for block in blocks:
            block.ref_cnt += 1


NULL = NS(is_null=True, block_id=0)


class Resident:
    block_size = 64

    def __init__(self, pool):
        self.req_to_blocks = defaultdict(list)
        self.block_pool = pool
        self._null_block = NULL
        self._record_new_block_ids = False
        self.new_block_ids = []
        self.num_cached_block = {}

    def get_num_host_import_blocks_to_allocate(self, *args):
        return 1

    def allocate_host_import_blocks(self, *args):
        raise AssertionError("offloaded import is not exercised here")

    def reclaimable_pages(self):
        return {(rid, page) for rid, blocks in self.req_to_blocks.items()
                for page, block in enumerate(blocks[:-2]) if not block.is_null}

    def get_resident_page(self, rid, page):
        blocks = self.req_to_blocks.get(rid, ())
        return blocks[page] if page < len(blocks) and not blocks[page].is_null else None

    def release_resident_page(self, rid, page, expected_block=None):
        block = self.get_resident_page(rid, page)
        if block is None or expected_block is not None and block is not expected_block:
            return None
        self.req_to_blocks[rid][page] = NULL
        self.block_pool.free_blocks([block])
        return block

    def adopt_resident_page(self, rid, page, block):
        blocks = self.req_to_blocks.get(rid)
        if blocks is None or page >= len(blocks) or not blocks[page].is_null:
            return False
        blocks[page] = block
        return True


class Hot:
    blocks_per_request = HOT_BLOCKS

    def __init__(self, pool):
        self.block_pool = pool
        self.req_to_blocks = defaultdict(list)
        self.hot_required = set()
        self.num_cached_block = {}

    def require_hot(self, rid):
        self.hot_required.add(rid)

    def get_num_required_blocks(self, rid):
        return max(self.blocks_per_request - len(self.req_to_blocks.get(rid, ())), 0)

    def get_num_host_import_blocks_to_allocate(self, rid):
        return self.get_num_required_blocks(rid)

    def get_num_blocks_to_allocate(self, rid, *args, **kwargs):
        return self.get_num_required_blocks(rid) if rid in self.hot_required else 0

    def allocate_new_blocks(self, rid, *args):
        if rid not in self.hot_required:
            return []
        blocks = self.block_pool.get_new_blocks(self.get_num_required_blocks(rid))
        self.req_to_blocks[rid].extend(blocks)
        return blocks

    def activate_hot(self, rid):
        self.require_hot(rid)
        return self.allocate_new_blocks(rid)

    def has_hot(self, rid):
        return len(self.req_to_blocks.get(rid, ())) == self.blocks_per_request

    def pop_blocks_for_free(self, rid):
        self.hot_required.discard(rid)
        return self.req_to_blocks.pop(rid, [])


class Native:
    """Restated native coordinator surface used by the dynamic subclass."""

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
        self.max_spill_pages = 10_000
        self.block_table_updates = set()
        self._shadow_gpu_to_host = {}

    def _get_request_state(self, rid):
        return self.request_states.setdefault(rid, NS(valid_pages=set(), pending_pages={}))

    def _plan_spill(self, rid, page, *, release_after, after_forward):
        if any(m.get_resident_page(rid, page) is None for m in self.resident_managers):
            return False
        state = self._get_request_state(rid)
        transfer = self.next_spill_id
        self.next_spill_id += 1
        state.pending_pages[page] = transfer
        self.pending_spills[transfer] = NS(release_after=release_after, rid=rid, page=page, state=state,
                                           after_forward=after_forward)
        self.spills_to_send.append(transfer)
        return True

    def update_spills(self, enqueued, completed):
        for transfer, count in completed.items():
            if count == TP and transfer in self.pending_spills:
                pending = self.pending_spills.pop(transfer)
                pending.state.pending_pages.pop(pending.page)
                if self.request_states.get(pending.rid) is pending.state:
                    pending.state.valid_pages.add(pending.page)

    def build_offload_command(self):
        command = NS(page_transfers=self.spills_to_send)
        self.spills_to_send = []
        return command

    def has_pending_work(self):
        return bool(self.spills_to_send or self.pending_spills)

    def has_pending_reclamation(self):
        return False

    def complete_host_import(self, rid, tokens):
        state = self._get_request_state(rid)
        state.valid_pages = set(range(tokens // 64))

    def free(self, rid):
        self.request_states.pop(rid, None)


dc.install_manager_hooks(NS(HiSparseResidentManager=Resident, HiSparseHotManager=Hot))


class Harness:
    def __init__(self, *, pool=4000, initial_tier=0, plan=None, thresholds=None, **switches):
        defaults = dict(active_reclaim_batch_margin_blocks=0, candidate_page_linear_scan=False)
        built = dm.build(checkpoint(), initial_tier=initial_tier, switches=dict(defaults, **switches),
                         thresholds=dict(dict(dwell_steps=1, reserve_blocks=0, low_watermark_blocks=0),
                                         **(thresholds or {})))
        self.manifest = dm.parse(dm.canonical(built))
        self.order = self.manifest.layer_order
        self.pool = Pool(pool)
        self.host = NS(block_pool=Pool(100_000), req_to_blocks={})
        self.resident = [Resident(self.pool) for _ in range(LAYERS)]
        self.hot = [Hot(self.pool) for _ in range(LAYERS)]
        groups = [NS(layer_names=[f"model.layers.{i}.self_attn.attn.hisparse_resident"]) for i in range(LAYERS)]
        groups += [NS(layer_names=[f"model.layers.{i}.self_attn.attn.hisparse_hot"]) for i in range(LAYERS)]
        groups.append(NS(layer_names=[]))
        force = dm.force_plan(self.manifest, plan, start_step=2, interval=2) if plan else None
        cls = dc.make_coordinator_class(Native, self.manifest, force_plan=force)
        self.owner = cls(NS(kv_cache_groups=groups), (*self.resident, *self.hot, self.host), 4096)
        self.owner.set_inflight_batches(0)

    def layer(self, position):
        return self.order[position]

    def add_request(self, rid, pages, *, valid=True):
        for manager in self.resident:
            manager.req_to_blocks[rid].extend(self.pool.get_new_blocks(pages))
        self.host.req_to_blocks[rid] = self.host.block_pool.get_new_blocks(pages)
        if valid:
            self.owner._get_request_state(rid).valid_pages.update(range(pages))
        for position in range(self.owner.policy.active_layers):
            self.hot[self.layer(position)].activate_hot(rid)

    def nulls(self, position):
        return sum(block.is_null for blocks in self.resident[self.layer(position)].req_to_blocks.values()
                   for block in blocks)

    def ack_spills(self, owner=None, transfers=None):
        owner = owner or self.owner
        pending = list(owner.pending_spills) if transfers is None else transfers
        owner.build_offload_command()
        owner.update_spills({t: TP for t in pending}, {t: TP for t in pending})

    def restore(self, fail_ranks=0):
        command = self.owner.build_offload_command()
        ids = [c.transfer_id for c in command.restore_pages]
        if fail_ranks:
            completed = {restore_failure_marker(t): fail_ranks for t in ids}
            completed.update({t: TP - fail_ranks for t in ids} if fail_ranks < TP else {})
        else:
            completed = {t: TP for t in ids}
        self.owner.update_spills({t: TP for t in ids}, completed)
        return command


class CoordinatorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {dm.RECEIPTS_ENV: self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def receipts(self):
        path = Path(self.tmp.name) / "scheduler.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def transitions(self):
        return [(r["action"], r["from_tier"], r["target_tier"], r["detail"]) for r in self.receipts()
                if r["event"] == "glm_dynamic_transition"]

    def test_binds_one_resident_and_hot_group_per_layer_in_frozen_order(self):
        h = Harness(initial_tier=2)
        owner = h.owner
        self.assertEqual(len(owner._resident), LAYERS)
        self.assertEqual(owner.route_layers, tuple(sorted(h.order[:24])))
        self.assertTrue(owner.group_offloaded(23) and not owner.group_offloaded(24))
        self.assertEqual(h.resident[h.layer(5)].dynamic_group_index, 5)
        self.assertEqual(self.receipts()[0]["event"], "glm_dynamic_bind")
        bad = [NS(layer_names=["model.layers.0.self_attn.attn.hisparse_resident",
                               "model.layers.1.self_attn.attn.hisparse_resident"])]
        cls = dc.make_coordinator_class(Native, h.manifest)
        with self.assertRaises(ValueError):
            cls(NS(kv_cache_groups=bad + [NS(layer_names=[])]), (h.resident[0], h.host), 1)

    def test_allocator_pressure_grows_two_unequal_tiers_and_releases_only_backed_pages(self):
        h = Harness(pool=1000)
        h.add_request("a", 10)
        free = h.pool.get_num_free_blocks()
        reclaimed = h.owner.reclaim_resident_blocks(0, 300)
        owner = h.owner
        self.assertEqual(owner.policy.tier, 2)
        self.assertEqual(owner.route_layers, tuple(sorted(h.order[:24])))
        for position in range(24):
            self.assertEqual(h.nulls(position), 8)
            self.assertTrue(h.hot[h.layer(position)].has_hot("a"))
        self.assertTrue(all(h.nulls(p) == 0 for p in range(24, LAYERS)))
        self.assertEqual(reclaimed, 24 * (8 - HOT_BLOCKS))
        self.assertEqual(h.pool.get_num_free_blocks(), free + reclaimed)
        self.assertEqual(self.transitions()[-2:], [("propose", 0, 2, None), ("commit", 0, 2, None)])
        owner._check_missing()

    def test_unbacked_pages_spill_before_release_and_commit_at_the_barrier(self):
        h = Harness(pool=1000)
        h.add_request("a", 10, valid=False)
        h.owner.reclaim_resident_blocks(0, 60)
        owner = h.owner
        self.assertIsNotNone(owner.policy.pending)
        self.assertTrue(owner.needs_drain and owner._spill_releases)
        self.assertEqual(h.nulls(0), 0)
        h.ack_spills()
        owner.process_transition_at_barrier()
        self.assertIsNone(owner.policy.pending)
        self.assertEqual(owner.policy.tier, 1)
        self.assertGreater(h.nulls(0), 0)
        self.assertFalse(owner.needs_drain)

    def test_relieved_pressure_restores_one_tier_on_every_rank_then_frees_hot(self):
        h = Harness(pool=1500)
        h.add_request("a", 10)
        h.owner.reclaim_resident_blocks(0, 60)
        owner = h.owner
        self.assertEqual(owner.policy.tier, 1)
        released = sum(h.nulls(p) for p in range(12))
        proposal = owner.observe_pressure(0)
        self.assertEqual((proposal.reason, proposal.tier), ("pressure_relieved", 0))
        self.assertEqual(len(owner._restore_to_send), released)
        touched = [p for p in range(12) if h.nulls(p)]
        self.assertLess(len(touched), 12)
        self.assertEqual({c.group_index for c in owner._restore_to_send},
                         {owner._resident[p][0] for p in touched})
        command = h.restore()
        self.assertEqual(command.route_layers, tuple(sorted(h.order[:12])))
        owner.process_transition_at_barrier()
        self.assertEqual(owner.policy.tier, 0)
        self.assertEqual(sum(h.nulls(p) for p in range(LAYERS)), 0)
        self.assertFalse(any(h.hot[h.layer(p)].req_to_blocks for p in range(12)))
        self.assertEqual(owner.build_offload_command().route_layers, ())

    def test_voted_restore_failure_keeps_the_old_tier_and_frees_reservations(self):
        h = Harness(pool=1500)
        h.add_request("a", 10)
        h.owner.reclaim_resident_blocks(0, 60)
        owner = h.owner
        before = h.pool.get_num_free_blocks()
        owner.observe_pressure(0)
        self.assertLess(h.pool.get_num_free_blocks(), before)
        h.restore(fail_ranks=TP)
        owner.process_transition_at_barrier()
        self.assertEqual((owner.policy.tier, owner.policy.pending), (1, None))
        self.assertEqual(h.pool.get_num_free_blocks(), before)
        self.assertEqual(self.transitions()[-1], ("abort", 1, 0, "worker_restore_failed"))
        self.assertGreater(h.nulls(0), 0)
        owner._check_missing()

    def test_split_restore_votes_stop_the_worker_group(self):
        h = Harness(pool=1500)
        h.add_request("a", 10)
        h.owner.reclaim_resident_blocks(0, 60)
        h.owner.observe_pressure(0)
        h.restore(fail_ranks=3)
        with self.assertRaises(RuntimeError):
            h.owner.process_transition_at_barrier()

    def test_restore_waits_for_capacity_and_reports_why(self):
        h = Harness(pool=1000, thresholds=dict(low_watermark_blocks=100))
        h.add_request("a", 10)
        h.owner.reclaim_resident_blocks(0, 300)
        self.assertEqual(h.owner.policy.tier, 2)
        h.pool.free = 150
        proposal = h.owner.observe_pressure(0)
        self.assertEqual(proposal.reason, "restore_capacity_unavailable")
        holds = [r for r in self.receipts() if r["event"] == "glm_dynamic_hold"]
        self.assertEqual(holds[-1]["reason"], "restore_capacity_unavailable")
        self.assertEqual(h.owner.policy.tier, 2)

    def test_repeated_up_and_down_keeps_pool_accounting(self):
        h = Harness(pool=1500)
        h.add_request("a", 10)
        h.add_request("b", 6)
        baseline = h.pool.get_num_free_blocks()
        for _ in range(3):
            h.owner.reclaim_resident_blocks(0, 60)
            self.assertEqual(h.owner.policy.tier, 1)
            h.owner.observe_pressure(0)
            h.restore()
            h.owner.process_transition_at_barrier()
            self.assertEqual(h.owner.policy.tier, 0)
            self.assertEqual(h.pool.get_num_free_blocks(), baseline)
        epochs = [r["epoch"] for r in self.receipts() if r["event"] == "glm_dynamic_transition"
                  and r["action"] == "commit"]
        self.assertEqual(epochs, sorted(epochs))
        self.assertEqual(len(epochs), 6)

    def test_forced_plan_moves_real_payload_through_follower_owner_and_s78_tiers(self):
        h = Harness(pool=6000, plan=[1, 5, 6, 9, 8])
        h.add_request("a", 6)
        owner = h.owner
        expected = [1, 5, 6, 9, 8]
        for step in range(1, 12):
            owner.set_inflight_batches(1)
            owner.build_offload_command()
            owner.set_inflight_batches(0)
            if owner.needs_drain:
                owner.process_transition_at_barrier()
                if owner._restore_started:
                    h.restore()
                    owner.process_transition_at_barrier()
        commits = [t for t in self.transitions() if t[0] == "commit"]
        self.assertEqual([t[2] for t in commits], expected)
        self.assertEqual(owner.policy.tier, 8)
        self.assertEqual(h.nulls(73), 4)
        self.assertEqual(sum(h.nulls(p) for p in range(74, LAYERS)), 0)
        forced = [r for r in self.receipts() if r["event"] == "glm_dynamic_transition" and r["action"] == "commit"]
        self.assertTrue(all(r["forced_at_step"] is not None and r["reason"] == "forced_plan" for r in forced))
        self.assertGreater(forced[0]["reclaimed_blocks"], 0)
        self.assertGreater(forced[-1]["restore_pages"], 0)

    def test_forced_growth_spills_unbacked_history_first(self):
        h = Harness(pool=3000, plan=[1])
        h.add_request("a", 6, valid=False)
        owner = h.owner
        owner.set_inflight_batches(1)
        owner.build_offload_command()
        owner.build_offload_command()
        owner.set_inflight_batches(0)
        owner.process_transition_at_barrier()
        self.assertIsNotNone(owner.policy.pending)
        self.assertEqual(h.nulls(0), 0)
        h.ack_spills()
        owner.process_transition_at_barrier()
        self.assertEqual(owner.policy.tier, 1)
        self.assertEqual(h.nulls(0), 4)

    def test_growth_gives_up_after_the_spill_deadline(self):
        h = Harness(pool=1000)
        h.add_request("a", 10, valid=False)
        h.owner.reclaim_resident_blocks(0, 60)
        with patch.object(dc, "monotonic", return_value=h.owner._transition["started"] + dc.SPILL_DEADLINE_SECONDS + 1):
            h.owner.process_transition_at_barrier()
        self.assertEqual((h.owner.policy.tier, h.owner.policy.pending), (0, None))
        self.assertEqual(self.transitions()[-1][3], "spill_deadline_exceeded")

    def test_inflight_reclaim_uses_only_offloaded_backed_pages(self):
        h = Harness(pool=1500, initial_tier=1)
        h.add_request("a", 10)
        owner = h.owner
        owner.set_sealed_wave_imports_ready(True)
        owner.set_inflight_batches(2)
        free = h.pool.get_num_free_blocks()
        self.assertEqual(owner.reclaim_resident_blocks(0, 20), 20)
        self.assertEqual(h.pool.get_num_free_blocks(), free + 20)
        self.assertTrue(all(h.nulls(p) == 0 for p in range(12, LAYERS)))
        self.assertEqual(owner.inflight_native_reclaim_stats["fully_satisfied"], 1)
        self.assertEqual(owner.reclaim_resident_blocks(0, 10_000), 12 * 8 - 20)
        self.assertTrue(owner._drain_requested and owner._deferred_required_free)

    def test_prewarm_and_decode_backup_follow_the_sealed_wave_gate(self):
        h = Harness(pool=1500, initial_tier=1)
        h.add_request("a", 10)
        owner = h.owner
        for position in range(12):
            h.hot[h.layer(position)].pop_blocks_for_free("a")
        self.assertTrue(owner.prepare_sealed_wave_decode())
        prewarm = [r for r in self.receipts() if r["event"] == "glm_dynamic_sealed_decode_prewarm"][-1]
        self.assertEqual(prewarm["activations"], 3)
        self.assertEqual(prewarm["hot_blocks_allocated"], 3 * HOT_BLOCKS)
        owner.set_sealed_wave_imports_ready(True)
        for manager in h.resident:
            manager.req_to_blocks["a"].extend(h.pool.get_new_blocks(4))
        h.host.req_to_blocks["a"] += h.host.block_pool.get_new_blocks(4)
        running = [NS(request_id="a", num_computed_tokens=14 * 64, num_prompt_tokens=10 * 64)]
        # Three warm layers hold 21 durable pages; two new pages cover the last five blocks.
        owner.plan_sealed_decode_backup(running, required=h.pool.get_num_free_blocks() + 26, scheduler_step=7)
        backups = [p for p in owner.pending_spills.values() if p.after_forward]
        self.assertEqual(sorted(p.page for p in backups), [10, 11])

    def test_restore_count_short_circuit_and_candidate_scan_switches(self):
        self.assertEqual(dc._count_restore_nulls([[NULL, NULL], [NULL]], 1), 2)
        self.assertEqual(dc._count_restore_nulls([[NULL], [NS(is_null=False)]], 5), 1)
        h = Harness(pool=1000, candidate_page_linear_scan=True)
        h.add_request("a", 5)
        with self.assertRaises(ValueError):
            h.owner._candidate_pages(0)
        Resident._candidate_scan_methods = (Resident.__dict__["reclaimable_pages"],
                                            Resident.__dict__["get_resident_page"])
        try:
            self.assertEqual(h.owner._candidate_pages(0), [("a", 0), ("a", 1), ("a", 2)])
        finally:
            del Resident._candidate_scan_methods

    def test_held_tier_control_reclaims_inside_its_layout_but_never_moves(self):
        h = Harness(pool=1000, initial_tier=2, hold_tier=True)
        h.add_request("a", 10)
        reclaimed = h.owner.reclaim_resident_blocks(0, 10_000)
        self.assertEqual(h.owner.policy.tier, 2)
        # Hot regions already exist at the held tier, so all eight sealed pages per layer free.
        self.assertEqual(reclaimed, 24 * 8)
        self.assertEqual(h.owner.observe_pressure(0).reason, "tier_held")
        self.assertFalse([r for r in self.receipts() if r["event"] == "glm_dynamic_transition"])
        with self.assertRaises(ValueError):
            Harness(initial_tier=2, hold_tier=True, plan=[3])

    def test_exact_sealed_hot_demand_is_gated(self):
        h = Harness(pool=1000, initial_tier=1)
        h.add_request("a", 5)
        hot = h.hot[h.layer(0)]
        hot.pop_blocks_for_free("a")
        hot.num_cached_block["a"] = 0
        self.assertEqual(hot.get_num_host_import_blocks_to_allocate("a"), HOT_BLOCKS)
        h.owner.set_sealed_wave_imports_ready(True)
        self.assertEqual(hot.get_num_host_import_blocks_to_allocate("a"), 0)
        self.assertEqual(h.hot[h.layer(40)].get_num_host_import_blocks_to_allocate("a"), 0)
        self.assertEqual(h.hot[h.layer(40)].allocate_new_blocks("a"), [])


if __name__ == "__main__":
    unittest.main()
