from pathlib import Path
import json
import unittest

from runtime import elastic_config as ec
from runtime import elastic_policy as ep

FIXTURES = Path(__file__).with_name("fixtures") / "elastic"


def base(**layers):
    return {"schema": ec.SCHEMA, "model": "minimax_m3", "layers": {"eviction_order": [[0, 1], [2]], **layers}}


class ParseTests(unittest.TestCase):
    def test_empty_host_writeback_flag_is_opt_in_for_steady_minimax(self):
        stock = ec.parse(base())
        self.assertFalse(stock.feature("skip_empty_host_writeback"))
        self.assertNotIn("skip_empty_host_writeback", stock.as_dict()["features"])
        explicit_off = ec.parse(base() | {"features": {"skip_empty_host_writeback": False}})
        self.assertEqual(explicit_off.resolve(range(3)).digest, stock.resolve(range(3)).digest)
        opt_in = base() | {"features": {"skip_empty_host_writeback": True}}
        config = ec.parse(opt_in)
        self.assertTrue(config.feature("skip_empty_host_writeback"))
        self.assertNotEqual(config.digest, stock.digest)
        for change in ({"model": "dsa"}, {"mode": "smooth"}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "requires minimax_m3 steady"):
                ec.parse(opt_in | change)

    def test_resident_ingress_quota_is_a_minimax_only_resolved_setting(self):
        stock = ec.parse(base())
        self.assertEqual(stock.resident_ingress_block_quota, 2)
        self.assertEqual(ec.parse(base() | {"resident_ingress_block_quota": 2}).digest, stock.digest)
        for quota in (8, 16):
            with self.subTest(quota=quota):
                resolved = ec.parse(base() | {"resident_ingress_block_quota": quota}).resolve(range(3))
                self.assertEqual(resolved.resident_ingress_block_quota, quota)
                self.assertEqual(resolved.as_dict()["resident_ingress_block_quota"], quota)
                self.assertNotEqual(resolved.digest, stock.resolve(range(3)).digest)
        for quota in (True, 8.0, "8", 4):
            with self.subTest(quota=quota), self.assertRaisesRegex(ValueError, "quota must be"):
                ec.parse(base() | {"resident_ingress_block_quota": quota})
        for model in ("dsa", "deepseek_v4"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "quota requires minimax"):
                ec.parse(base() | {"model": model, "resident_ingress_block_quota": 8})

    def test_every_fixture_parses_and_explains_its_levels(self):
        for path in sorted(FIXTURES.glob("*.json")):
            with self.subTest(path.name):
                config, digest = ec.read(path)
                self.assertEqual(len(digest), 64)
                if config.resolved:
                    self.assertEqual(config.offloaded(0), frozenset(config.always_offload))
                    self.assertEqual(len(config.offloaded(config.max_level)), len(config.managed))

    def test_groups_flat_lists_and_granularity(self):
        flat = ec.parse(base(eviction_order=[5, 4, 3, 2, 1], granularity=2))
        self.assertEqual(flat.groups, ((5, 4), (3, 2), (1,)))
        self.assertEqual(flat.offloaded(2), frozenset({2, 3, 4, 5}))
        self.assertEqual(flat.max_level, 3)
        self.assertEqual(ec.parse(base()).precapture_levels(), [0, 1, 2])

    def test_rejections(self):
        bad = [
            dict(base(), schema="hisparse-study-config-v1"),
            dict(base(), model="qwen"),
            dict(base(), extra=1),
            base(eviction_order=[[0], 1]),
            base(eviction_order=[[0, 1], [1]]),
            base(eviction_order=[[0]], always_offload=[0]),
            base(eviction_order=[[0]], granularity=2),
            base(eviction_order=[0, 1], granularity=0),
            base(always_offload=ec.SHARED_INDEX_FOLLOWERS),
            base(eviction_order=[[0]], pinned_resident=[0]),
            dict(base(), controller={"low_watermark": 0.95}),
            dict(base(), controller={"initial_level": 3}),
            dict(base(), memory={"chunk_mib": 3}),
            dict(base(), features={"fused": True}),
            dict(base(), slo={"tail_factor": 1.2}),
        ]
        for data in bad:
            with self.subTest(data=json.dumps(data)[:120]), self.assertRaises(ValueError):
                ec.parse(data)

    def test_steady_mode_has_no_stale_hits_and_slo_enables_admission(self):
        steady = ec.parse(dict(base(), features={"stale_hits": True}))
        self.assertFalse(steady.feature("stale_hits"))
        smooth = ec.parse(dict(base(), mode="smooth", slo={"tpot_ms": 50}))
        self.assertTrue(smooth.feature("stale_hits") and smooth.feature("slo_admission"))
        self.assertEqual(smooth.slo, {"tpot_ms": 50.0, "tail_factor": 1.1, "margin_ms": 1.0})
        self.assertFalse(ec.parse(dict(base(), model="deepseek_v4", features={"compaction": True}))
                         .feature("compaction"))

    def test_combined_peak_readback_is_an_opt_in_boolean(self):
        self.assertFalse(ec.parse(base()).feature("combined_peak_readback"))
        self.assertTrue(ec.parse(dict(base(), features={"combined_peak_readback": True}))
                        .feature("combined_peak_readback"))
        with self.assertRaisesRegex(ValueError, "features values must be booleans"):
            ec.parse(dict(base(), features={"combined_peak_readback": 1}))

    def test_batched_writeback_is_an_opt_in_for_minimax_only(self):
        self.assertFalse(ec.parse(base()).feature("batched_writeback"))
        self.assertTrue(ec.parse(dict(base(), features={"batched_writeback": True}))
                        .feature("batched_writeback"))
        for model in ("dsa", "deepseek_v4"):
            with self.subTest(model=model):
                self.assertFalse(ec.parse(dict(base(), model=model)).feature("batched_writeback"))
                with self.assertRaisesRegex(ValueError, r"features\.batched_writeback.*minimax_m3"):
                    ec.parse(dict(base(), model=model, features={"batched_writeback": True}))

    def test_allocated_host_writeback_is_an_independent_minimax_opt_in(self):
        self.assertFalse(ec.parse(base()).feature("allocated_host_writeback"))
        enabled = ec.parse(dict(base(), features={"allocated_host_writeback": True}))
        self.assertTrue(enabled.feature("allocated_host_writeback"))
        self.assertFalse(enabled.feature("batched_writeback"))
        for model in ("dsa", "deepseek_v4"):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "allocated_host_writeback"):
                ec.parse(dict(base(), model=model, features={"allocated_host_writeback": True}))


class ResolveTests(unittest.TestCase):
    def test_glm51_prior_is_explicit_and_does_not_require_profile(self):
        cfg, _ = ec.read(FIXTURES / "glm51_quant_steady.json")
        self.assertEqual(cfg.groups, "by_layer_id")
        self.assertEqual(cfg.resolve(range(12)).groups, (tuple(range(1, 9)), (9, 10, 11)))

    def test_symbolic_lists_resolve_against_the_bound_model(self):
        config = ec.parse({"schema": ec.SCHEMA, "model": "dsa", "mode": "smooth",
                           "layers": {"eviction_order": ec.BY_MISS_RATE, "granularity": 2,
                                      "always_offload": ec.SHARED_INDEX_FOLLOWERS, "pinned_resident": [0]}})
        self.assertFalse(config.resolved)
        with self.assertRaises(ValueError):
            config.offloaded(0)
        rates = {1: 0.4, 4: 0.1, 5: 0.2, 7: 0.05}
        bound = config.resolve(range(8), followers=(2, 3, 6), miss_rate=lambda layer: rates.get(layer, 0.3))
        self.assertEqual(bound.groups, ((7, 4), (5, 1)))
        self.assertEqual(bound.always_offload, (2, 3, 6))
        self.assertEqual(bound.max_level, 2)
        self.assertNotIn(0, bound.offloaded(2))

    def test_unknown_layers_are_rejected_at_bind(self):
        config = ec.parse(base())
        with self.assertRaises(ValueError):
            config.resolve(range(2))
        self.assertEqual(config.resolve(range(3)).groups, config.groups)

    def test_measured_profile_fills_only_defaults(self):
        config, _ = ec.read(FIXTURES / "minimax_m3_steady.json")
        profile = ep.load_profile(config, Path(__file__).parents[1])
        self.assertEqual(len(profile["miss_rate"]["65536"]), 60)
        explicit = ec.parse(dict(base(), profile={"measurements": config.profile["measurements"], "fixed_us": 7.0}))
        self.assertEqual(ep.load_profile(explicit, Path(__file__).parents[1])["fixed_us"], 7.0)


if __name__ == "__main__":
    unittest.main()
