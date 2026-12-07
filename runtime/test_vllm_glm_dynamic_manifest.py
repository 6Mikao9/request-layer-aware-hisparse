from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from runtime import vllm_glm_dynamic_manifest as dm
from runtime.vllm_glm_dynamic_policy import Pressure, TierPolicy

OWNERS = (0, 1, 2, *range(6, 78, 4))


def checkpoint(**extra):
    base = dict(model_type="glm_moe_dsa", architectures=["GlmMoeDsaForCausalLM"], num_hidden_layers=78,
                kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, index_topk=2048,
                index_topk_freq=4, index_skip_topk_offset=3)
    return dict(base, **extra)


def miss_table(path, rates):
    path.write_text(json.dumps(dict(schema=dm.MISS_SCHEMA, metric="max-rank decode miss rate",
                                    source="calibration wave c9", owners={str(k): v for k, v in rates.items()})))
    return dm.load_owner_miss(path)


class TopologyTest(unittest.TestCase):
    def test_checkpoint_selector_pattern_gives_21_owners_and_57_followers(self):
        topology = dm.topology_from_config(checkpoint())
        self.assertEqual(topology.leaders, OWNERS)
        self.assertEqual(len(topology.followers), 57)
        self.assertEqual(topology.groups[:3], ((0,), (1,), (2, 3, 4, 5)))
        self.assertEqual(topology.groups[-1], (74, 75, 76, 77))
        types = ["shared" if owner != layer else "full" for layer, owner in enumerate(topology.owners)]
        self.assertEqual(dm.topology_from_config(dict(checkpoint(), indexer_types=types)), topology)
        only_types = checkpoint(indexer_types=types)
        del only_types["index_topk_freq"], only_types["index_skip_topk_offset"]
        self.assertEqual(dm.topology_from_config(only_types), topology)

    def test_checkpoint_disagreement_and_wrong_shapes_are_refused(self):
        types = ["full"] * 78
        with self.assertRaises(ValueError):
            dm.topology_from_config(checkpoint(indexer_types=types))
        with self.assertRaises(ValueError):
            dm.topology_from_config(checkpoint(index_topk_freq=1))
        with self.assertRaises(ValueError):
            dm.topology_from_config(checkpoint(num_hidden_layers=14))
        with self.assertRaises(ValueError):
            dm.Topology(tuple(range(78)))


class OrderAndTierTest(unittest.TestCase):
    def setUp(self):
        self.manifest = dm.build(checkpoint())

    def test_followers_unload_farthest_first_with_descending_ties(self):
        order = self.manifest["layer_order"]
        self.assertEqual(order[:12], [77, 73, 69, 65, 61, 57, 53, 49, 45, 41, 37, 33])
        self.assertEqual(order[19:21], [76, 72])
        self.assertLess(order.index(5), order.index(4))
        self.assertLess(order.index(4), order.index(3))
        self.assertEqual(set(order[:57]) & set(OWNERS), set())
        self.assertEqual(order[57:], list(OWNERS))
        self.assertEqual(self.manifest["order"]["owners"]["kind"], "unmeasured")
        self.assertFalse(self.manifest["formal"])

    def test_measured_owner_order_is_ascending_with_frozen_source(self):
        rates = {owner: (0.5 if owner in (2, 6) else 0.1) for owner in OWNERS}
        with tempfile.TemporaryDirectory() as tmp:
            table = miss_table(Path(tmp) / "miss.json", rates)
            manifest = dm.build(checkpoint(), owner_miss=table)
            self.assertEqual(manifest["layer_order"][-2:], [2, 6])
            self.assertEqual(manifest["layer_order"][57], 0)
            self.assertTrue(manifest["formal"])
            self.assertEqual(len(manifest["order"]["owners"]["sha256"]), 64)
            del rates[74]
            with self.assertRaises(ValueError):
                dm.build(checkpoint(), owner_miss=miss_table(Path(tmp) / "short.json", rates))

    def test_default_tiers_are_ten_states_with_unequal_steps_and_s78(self):
        tiers = self.manifest["tiers"]
        self.assertEqual(tiers, [0, 12, 24, 36, 48, 57, 63, 69, 74, 78])
        steps = [b - a for a, b in zip(tiers, tiers[1:])]
        self.assertEqual(steps, [12, 12, 12, 12, 9, 6, 6, 5, 4])
        masks = self.manifest["tier_masks"]
        self.assertEqual(masks[0], [])
        self.assertEqual(masks[-1], list(range(78)))
        self.assertTrue(set(masks[5]).isdisjoint(OWNERS) and len(masks[5]) == 57)
        manifest = dm.parse(dm.canonical(self.manifest))
        self.assertEqual(manifest.tier_of(masks[6]), 6)
        self.assertEqual(manifest.offloaded(9), frozenset(range(78)))
        with self.assertRaises(ValueError):
            manifest.tier_of(masks[6][:-1])
        for bad in ([0, 12, 24, 36, 48, 63, 69, 74, 78, 79], [0, 12, 24, 36, 48, 57, 78],
                    [0, 12, 24, 36, 48, 57, 63, 69, 77], [0, 12, 12, 36, 48, 57, 63, 69, 74, 78],
                    [1, 12, 24, 36, 48, 57, 63, 69, 74, 78]):
            with self.assertRaises(ValueError):
                dm.build(checkpoint(), tiers=bad)

    def test_digest_is_canonical_and_detects_edits(self):
        again = dm.build(checkpoint())
        self.assertEqual(again["digest"], self.manifest["digest"])
        self.assertEqual(dm.parse(json.dumps(self.manifest, indent=3).encode()).digest, self.manifest["digest"])
        edited = json.loads(json.dumps(self.manifest))
        edited["thresholds"]["dwell_steps"] = 2
        with self.assertRaises(ValueError):
            dm.parse(json.dumps(edited).encode())
        with self.assertRaises(ValueError):
            dm.parse(b'{"schema": 1, "schema": 2}')
        swapped = json.loads(json.dumps(self.manifest))
        swapped["layer_order"][0], swapped["layer_order"][1] = swapped["layer_order"][1], swapped["layer_order"][0]
        del swapped["digest"]
        with self.assertRaises(ValueError):
            dm.validate(swapped)

    def test_seeded_random_control_keeps_roles_and_is_frozen(self):
        control = dm.build(checkpoint(), random_seed=13)
        order = control["layer_order"]
        self.assertEqual(set(order[:57]), set(dm.topology_from_config(checkpoint()).followers))
        self.assertNotEqual(order[:57], self.manifest["layer_order"][:57])
        self.assertEqual(dm.build(checkpoint(), random_seed=13)["digest"], control["digest"])
        self.assertNotEqual(dm.build(checkpoint(), random_seed=14)["digest"], control["digest"])
        self.assertFalse(control["formal"])
        forged = json.loads(json.dumps(control))
        forged["order"]["owners"]["seed"] = 14
        del forged["digest"]
        with self.assertRaises(ValueError):
            dm.validate(forged)
        held = dm.parse(dm.canonical(dm.build(checkpoint(), initial_tier=2, switches=dict(hold_tier=True))))
        with self.assertRaises(ValueError):
            dm.force_plan(held, [3], start_step=1, interval=1)

    def test_switch_dependencies_and_defaults(self):
        switches = self.manifest["switches"]
        self.assertTrue(all(switches[key] for key in ("per_tier_graphs", "cross_layer_prefetch",
                                                      "active_reclaim_inflight_native", "exact_sealed_hot_demand",
                                                      "sealed_decode_page_fence", "verified_resident_backing")))
        self.assertEqual((switches["sealed_decode_prewarm_requests"], switches["sealed_decode_backup_pages"]), (3, 8))
        self.assertEqual(switches["active_reclaim_batch_margin_blocks"], 569)
        for bad in (dict(active_reclaim_inflight_native=False),
                    dict(sealed_decode_margin_blocks=4),
                    dict(sealed_decode_page_fence=False),
                    dict(verified_resident_backing=False),
                    dict(cross_layer_prefetch=1)):
            with self.assertRaises(ValueError):
                dm.build(checkpoint(), switches=bad)

    def test_thresholds_follow_the_planning_concurrency(self):
        manifest = dm.build(checkpoint(), planning=dict(gpu_kv_bytes_per_rank=22764257280, concurrency=9,
                                                        host_pool_gib=112, context_tokens=33280))
        self.assertEqual(manifest["thresholds"]["reserve_blocks"], 9 * 81)
        self.assertEqual(manifest["thresholds"]["low_watermark_blocks"], 2 * 9 * 81)
        capacity = manifest["capacity"]
        self.assertEqual(capacity["gpu_blocks"], 308760)
        self.assertEqual(capacity["hot_blocks_per_layer_request"], 64)
        rows = capacity["tiers"]
        self.assertEqual([row["S"] for row in rows], manifest["tiers"])
        self.assertEqual(rows[0]["blocks_per_token_page"], 81)
        self.assertEqual(rows[-1]["blocks_per_token_page"], 3)
        self.assertLess(rows[0]["max_context_tokens"], rows[5]["max_context_tokens"])
        self.assertLess(rows[0]["requests_at_context"], rows[-1]["requests_at_context"])
        self.assertEqual(capacity["host_page_bytes"], 78 * 73728)


class LoadAndPlanTest(unittest.TestCase):
    def test_launch_requires_the_frozen_sha_and_excludes_fixed_configs(self):
        manifest = dm.build(checkpoint())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            dm.write_new(path, manifest)
            sha = dm.sha256(path.read_bytes()).hexdigest()
            dm.load_manifest.cache_clear()
            with patch.dict(os.environ, {dm.ENV: str(path), dm.SHA_ENV: sha}, clear=False):
                os.environ.pop("VLLM_GLM_LAYER_CONFIG", None)
                self.assertEqual(dm.load_manifest().digest, manifest["digest"])
            dm.load_manifest.cache_clear()
            with patch.dict(os.environ, {dm.ENV: str(path), dm.SHA_ENV: "0" * 64}):
                with self.assertRaises(ValueError):
                    dm.load_manifest()
            dm.load_manifest.cache_clear()
            with patch.dict(os.environ, {dm.ENV: str(path), dm.SHA_ENV: sha, "VLLM_GLM_LAYER_CONFIG": "x"}):
                with self.assertRaises(ValueError):
                    dm.load_manifest()
            dm.load_manifest.cache_clear()

    def test_forced_plan_round_trip_and_one_tier_restores(self):
        manifest = dm.parse(dm.canonical(dm.build(checkpoint())))
        plan = dm.force_plan(manifest, [1, 2, 1, 0, 2, 5, 6, 9, 8], start_step=40, interval=32)
        self.assertEqual([s["direction"] for s in plan["steps"]],
                         ["up", "up", "down", "down", "up", "up", "up", "up", "down"])
        self.assertEqual(plan["steps"][-2]["S"], 78)
        self.assertEqual(dm.parse_plan(dm.canonical(plan), manifest), plan)
        for bad in ([2, 0], [0], [1, 1]):
            with self.assertRaises(ValueError):
                dm.force_plan(manifest, bad, start_step=1, interval=4)
        tampered = dict(plan, steps=[dict(plan["steps"][0], S=13)] + plan["steps"][1:])
        tampered["digest"] = dm.digest({k: v for k, v in tampered.items() if k != "digest"})
        with self.assertRaises(ValueError):
            dm.parse_plan(dm.canonical(tampered), manifest)

    def test_cli_build_verify_and_plan(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(checkpoint()))
            dm.main(["build", "--checkpoint-config", str(root / "config.json"), "--out", str(root / "m.json")])
            dm.main(["verify", str(root / "m.json"), "--checkpoint-config", str(root / "config.json")])
            dm.main(["force-plan", "--manifest", str(root / "m.json"), "--tiers", "1,0", "--out", str(root / "p.json")])
            self.assertEqual(json.loads((root / "p.json").read_text())["steps"][1]["S"], 0)
            with self.assertRaises(FileExistsError):
                dm.main(["build", "--checkpoint-config", str(root / "config.json"), "--out", str(root / "m.json")])


class TierPolicyTest(unittest.TestCase):
    def setUp(self):
        manifest = dm.build(checkpoint())
        self.order, self.tiers = manifest["layer_order"], manifest["tiers"]

    def policy(self, **kwargs):
        return TierPolicy(self.order, self.tiers, **dict(dict(dwell_steps=2, reserve_blocks=0,
                                                              low_watermark_blocks=10), **kwargs))

    def pressure(self, free, required, reclaim=100, restore=0, cost=0):
        n = len(self.tiers) - 1
        return Pressure(free, required, (reclaim,) * n, (restore,) * n,
                        hot_activation_blocks_by_tranche=(cost,) * n)

    def test_up_moves_by_at_most_two_unequal_tiers_and_records_fit(self):
        policy = self.policy()
        self.assertEqual(policy.propose(self.pressure(0, 250, reclaim=100, cost=10)).reason, "no_feasible_reclaim")
        decision = policy.propose(self.pressure(10, 250, reclaim=100, cost=10))
        self.assertEqual((decision.reason, decision.tier, decision.target), ("allocator_pressure", 2, 24))
        self.assertEqual(decision.projected_fit_tier, 3)
        policy.commit(decision.epoch, migration_complete=True)
        self.assertEqual(policy.tranche_layers(4), tuple(self.order[48:57]))
        decision = policy.propose(self.pressure(10, 80, reclaim=100, cost=10))
        self.assertEqual((decision.tier, decision.projected_fit_tier), (3, 3))
        self.assertEqual(policy.propose(self.pressure(10, 80)).reason, "proposal_pending")
        policy.abort(decision.epoch)
        self.assertEqual(policy.tier, 2)
        self.assertEqual(policy.propose(self.pressure(10, 80, reclaim=5, cost=10)).reason, "no_feasible_reclaim")

    def test_down_waits_for_dwell_and_restore_room(self):
        policy = self.policy(initial_tier=9)
        self.assertEqual(policy.propose(self.pressure(100, 0)).reason, "restore_dwell")
        decision = policy.propose(self.pressure(100, 0))
        self.assertEqual((decision.reason, decision.tier, decision.target), ("pressure_relieved", 8, 74))
        policy.commit(decision.epoch, migration_complete=True)
        self.assertEqual(policy.propose(self.pressure(100, 0, restore=95)).reason, "restore_capacity_unavailable")
        self.assertEqual(policy.propose(self.pressure(100, 0)).reason, "restore_dwell")
        self.assertEqual(policy.propose(self.pressure(5, 0)).reason, "above_low_watermark")
        with self.assertRaises(ValueError):
            policy.commit(99, migration_complete=True)

    def test_forced_plan_moves_one_restore_tier_at_a_time(self):
        policy = self.policy(initial_tier=3)
        with self.assertRaises(ValueError):
            policy.force(1)
        decision = policy.force(2)
        self.assertEqual((decision.reason, decision.target), ("forced_plan", 24))
        with self.assertRaises(ValueError):
            policy.force(4)
        policy.commit(decision.epoch, migration_complete=True)
        decision = policy.force(9)
        policy.commit(decision.epoch, migration_complete=True)
        self.assertEqual((policy.active_layers, policy.offload_layers()), (78, tuple(range(78))))
        with self.assertRaises(ValueError):
            TierPolicy(self.order, [0, 12, 78], max_up_tiers=3)


if __name__ == "__main__":
    unittest.main()
