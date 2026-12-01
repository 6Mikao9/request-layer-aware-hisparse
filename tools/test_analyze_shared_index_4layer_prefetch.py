"""Unit tests for the 4-layer shared-index prefetch theoretical analyzer."""

import json
import math
from pathlib import Path
import unittest

from tools.analyze_shared_index_4layer_prefetch import (
    REPO_ROOT,
    analyze,
    critical_miss_ceiling,
    group_exposed_stall_us,
    kv_capacity_for_regime,
)


class SharedIndex4LayerPrefetchTest(unittest.TestCase):
    def test_serialized_pcie_stall_physics(self):
        # Compute per layer = 100 us, slack = 0.2 -> windows: W1=80, W2=180, W3=280 us.
        # R-R-R-O: 1 follower with 280 us transfer fits exactly with 0 stall.
        r1 = group_exposed_stall_us([280.0], 100.0, slack_layers=0.2)
        self.assertTrue(r1["fully_hidden"])
        self.assertEqual(r1["exposed_us"], 0.0)

        # R-R-O-O: 2 followers with 150 us each -> L2 finishes at 150 <= 180 (0 stall),
        # L3 finishes at 300 > 280 -> 20 us exposed!
        r2 = group_exposed_stall_us([150.0, 150.0], 100.0, slack_layers=0.2)
        self.assertAlmostEqual(r2["exposed_us"], 20.0)
        self.assertEqual(r2["per_follower_stall_us"], [0.0, 20.0])

        # R-O-O-O: 3 followers with 100 us each -> L1=100>80 (+20 stall shifts timeline by 20),
        # L2 finishes at 200 <= 180+20 (0 extra stall), L3 finishes at 300 <= 280+20 (0 extra stall).
        r3 = group_exposed_stall_us([100.0, 100.0, 100.0], 100.0, slack_layers=0.2)
        self.assertAlmostEqual(r3["exposed_us"], 20.0)
        self.assertEqual(r3["per_follower_stall_us"], [20.0, 0.0, 0.0])

    def test_critical_miss_ceiling_matches_zero_stall_boundary(self):
        for n_off in (1, 2, 3):
            c = critical_miss_ceiling(
                n_off=n_off, batch=32, compute_per_layer_us=570.0, h2d_gbps=11.231
            )
            t_x = 4.096 + 32 * 2048 * c["critical_miss_rate"] * 512 / (11.231 * 1e3)
            res = group_exposed_stall_us([t_x] * n_off, 570.0, slack_layers=0.2)
            self.assertAlmostEqual(res["exposed_us"], 0.0, places=6)

            # 1% above ceiling must expose positive stall
            t_x_over = 4.096 + 32 * 2048 * (c["critical_miss_rate"] * 1.01) * 512 / (11.231 * 1e3)
            res_over = group_exposed_stall_us([t_x_over] * n_off, 570.0, slack_layers=0.2)
            self.assertGreater(res_over["exposed_us"], 0.0)

    def test_kv_capacity_matches_r2_baseline_geometry(self):
        # At TP8 43.35 GiB/rank, L=28672: current 60-idx all-resident gives B_max=32
        curr = kv_capacity_for_regime(
            budget_bytes=43352326144,
            ctx_tokens=28672,
            resident_main_layers=60,
            offloaded_main_layers=0,
            index_layers=60,
        )
        self.assertEqual(curr["b_max"], 32)
        r2 = kv_capacity_for_regime(
            budget_bytes=43352326144,
            ctx_tokens=28672,
            resident_main_layers=30,
            offloaded_main_layers=30,
            index_layers=15,
        )
        self.assertEqual(r2["b_max"], 70)

    def test_repo_measurements_produce_finite_complete_report(self):
        report = analyze(
            measurements_path=REPO_ROOT / "data/a100-hisparse-graph-and-c4-20261124.json",
            fixed8_path=REPO_ROOT / "results/minimax-fixed8-20261201/fixed8-calibration.json",
        )
        raw = json.dumps(report, allow_nan=False)
        self.assertIn("minimax-4layer-shared-index-prefetch-theory-v1", raw)
        self.assertEqual(len(report["wave_replays"]), 3)
        for wave in report["wave_replays"]:
            r1 = wave["scenarios"]["measured_comp_fitted_bw"]["anchor_layer"]["R-R-R-O"]
            self.assertEqual(r1["total_exposed_ms"], 0.0)
            self.assertEqual(r1["exposed_group_count"], 0)
        for row in report["critical_miss_ceilings"]:
            for bw_map in row["by_bw_gbps"].values():
                for pat in bw_map.values():
                    self.assertTrue(math.isfinite(pat["critical_miss_rate"]))


if __name__ == "__main__":
    unittest.main()
