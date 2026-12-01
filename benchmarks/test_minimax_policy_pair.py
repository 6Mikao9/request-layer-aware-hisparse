import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from benchmarks.minimax_policy_pair import PRESSURE_ONLY, generate, sha, validate_launch, validation_origin
from runtime.elastic_config import parse


class MatchedPair(unittest.TestCase):
    def test_independent_dataset_requires_bound_rid_revision_and_validation(self):
        from benchmarks.project_open_swe import REV, SOURCE

        with tempfile.TemporaryDirectory() as tmp:
            scan = Path(tmp) / "scan"
            h = "a" * 64
            row = {
                "input_sha256": h,
                "source_tag": "tag",
                "split": "validation",
                "source": {"repo": SOURCE, "revision": REV},
            }
            scan.write_text(json.dumps(row) + "\n")
            self.assertEqual(validation_origin(scan, ["tp4-" + h[:24]])["matched"], 1)
            self.assertFalse(
                validation_origin(None, ["tp4-" + h[:24]])["issue_overlap_verified"]
            )
            row["split"] = "train"
            scan.write_text(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                validation_origin(scan, ["tp4-" + h[:24]])

    def test_pairs_on_real_frozen_training_counters(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wave = root / "wave.json"
            wave.write_text('{"split":"validation","rids":["example"]}')
            args = NS(
                heldout_wave=wave,
                open_swe_scan=None,
                managed=48,
                group_size=8,
                initial_level=None,
                slo_ms=60,
                mem_fraction=0.94,
                host_ratio=2,
                host_budget_gib_per_rank=16,
                interval_steps=8,
                dwell_steps=512,
                backfill_gbps=6,
            )
            for fixed in (None, 2):
                args.out = root / str(fixed)
                args.fixed_level = fixed
                receipt = generate(args)
                configs = [
                    json.loads((args.out / n).read_bytes())
                    for n in ("D.json", "E.json")
                ]
                d, e = [parse(raw).resolve(range(60)) for raw in configs]
                self.assertEqual(d.features, e.features)
                self.assertEqual(d.controller, e.controller)
                for raw in configs:
                    raw.pop("mode")
                self.assertEqual(*configs)
                self.assertEqual(d.groups, e.groups)
                self.assertEqual(sorted(receipt["order"]), list(range(60)))
                self.assertEqual(
                    d.offloaded(d.controller["initial_level"]),
                    e.offloaded(e.controller["initial_level"]),
                )
                self.assertEqual(
                    (d.controller["min_level"], d.max_level),
                    (0, 6) if fixed is None else (2, 2),
                )
                self.assertEqual(
                    len(receipt["initial_resident_layers"]), 60 if fixed is None else 44
                )
                pair = args.out / "pair.json"
                self.assertTrue(
                    validate_launch(
                        pair, "D", args.out / "D.json", wave, 0.94, None, 16
                    )
                )
                with self.assertRaises(ValueError):
                    validate_launch(pair, "D", args.out / "E.json", wave, 0.94, 2, 16)
                with self.assertRaises(ValueError):
                    validate_launch(pair, "D", args.out / "D.json", wave, 0.94, 4, 16)
            wave.write_text('{"split":"train","rids":["example"]}')
            with self.assertRaises(ValueError):
                generate(args)

    def test_fixed_diagnostic_does_not_claim_uncalibrated_slo(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wave = root / "wave.json"
            wave.write_text('{"split":"validation","rids":["example"]}')
            args = NS(heldout_wave=wave, open_swe_scan=None, out=root / "pair",
                      managed=48, group_size=8, initial_level=None, fixed_level=1,
                      fixed_batch_diagnostic=True, slo_ms=60, mem_fraction=.94,
                      baseline_index_vmm=True,
                      host_ratio=2, host_budget_gib_per_rank=None, interval_steps=8,
                      dwell_steps=512, backfill_gbps=6)
            receipt = generate(args)
            for arm in ("D", "E"):
                cfg = parse(json.loads((args.out / f"{arm}.json").read_text())).resolve(range(60))
                self.assertIsNone(cfg.slo)
                self.assertFalse(cfg.feature("slo_admission"))
                self.assertTrue(cfg.feature("throughput_guard"))
                self.assertTrue(cfg.feature("index_vmm") and cfg.feature("resident_fused_store"))
                self.assertFalse(cfg.feature("write_through"))
                self.assertEqual(cfg.feature("resident_fastpath"), arm == "E")
                self.assertFalse(cfg.feature("allocated_host_writeback"))
            self.assertIn("not evaluated", receipt["admission_experiment"])
            args.fixed_level = None
            args.out = root / "invalid"
            with self.assertRaisesRegex(ValueError, "frozen level"):
                generate(args)

    def test_pressure_only_uses_all_training_groups_and_validates_admission_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wave = root / "wave.json"
            wave.write_text('{"split":"validation","rids":["example"]}')
            args = NS(heldout_wave=wave, open_swe_scan=None, out=root / "pair",
                      managed=60, group_size=8, initial_level=None, fixed_level=None,
                      pressure_only=True, slo_ms=None, mem_fraction=.94,
                      host_ratio=3, host_budget_gib_per_rank=None, interval_steps=8,
                      dwell_steps=512, backfill_gbps=6)
            receipt = generate(args)
            self.assertEqual(receipt["admission_experiment"], PRESSURE_ONLY)
            pair = args.out / "pair.json"
            for arm in ("D", "E"):
                config = args.out / f"{arm}.json"
                raw = json.loads(config.read_text())
                cfg = parse(raw).resolve(range(60))
                self.assertIsNone(cfg.slo)
                self.assertFalse(cfg.feature("slo_admission"))
                self.assertTrue(cfg.feature("throughput_guard"))
                self.assertEqual(cfg.controller["initial_level"], 0)
                self.assertEqual(cfg.controller["min_level"], 0)
                self.assertEqual(cfg.max_level, 8)
                self.assertEqual(cfg.precapture_levels(), list(range(9)))
                self.assertEqual(cfg.offloaded(cfg.max_level), set(range(60)))
                self.assertTrue(validate_launch(pair, arm, config, wave, .94, 3, None))

            raw["controller"]["initial_level"] = 1
            config.write_text(json.dumps(raw))
            receipt["configs"]["E"] = {
                "file_sha256": sha(config.read_bytes()),
                "resolved_sha256": parse(raw).resolve(range(60)).digest,
            }
            pair.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "automatic capacity policy"):
                validate_launch(pair, "E", config, wave, .94, 3, None)

            args.out = root / "invalid"
            args.initial_level = 1
            with self.assertRaisesRegex(ValueError, "starts at level 0"):
                generate(args)
            args.initial_level = 0
            args.fixed_level = 0
            with self.assertRaisesRegex(ValueError, "incompatible"):
                generate(args)
            args.fixed_level = None
            args.fixed_batch_diagnostic = True
            with self.assertRaisesRegex(ValueError, "incompatible"):
                generate(args)


if __name__ == "__main__":
    unittest.main()
