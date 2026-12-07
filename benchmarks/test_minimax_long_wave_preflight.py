import unittest

from benchmarks.minimax_long_wave_preflight import preflight


GPU_BYTES = 12_234_915_840
HOST_BYTES = 12_232_949_760


class MiniMaxLongWavePreflightTests(unittest.TestCase):
    def check(self, b, length, *, tp=4, layers=60, native=None):
        return preflight([length] * b, tp=tp, offloaded_layers=layers,
                         gpu_budget_bytes=GPU_BYTES, host_budget_bytes=HOST_BYTES,
                         native_capacities=native)

    def test_b32_index_alone_exceeds_old_pool_for_tp4_and_tp8(self):
        a, b = (self.check(32, 24_931, tp=tp) for tp in (4, 8))
        self.assertEqual(a["full_wave_rows"], 815_104)
        for result in (a, b):
            self.assertEqual(result["status"], "impossible")
            self.assertGreater(result["gpu_bytes_per_rank"]["minimum_index"], GPU_BYTES)
            self.assertEqual(result["hot_rows"], 135_168)
        self.assertEqual(a["gpu_bytes_per_rank"], b["gpu_bytes_per_rank"])

    def test_b16_can_fit_gpu_floor_but_fail_host_and_logical_cap(self):
        result = self.check(16, 24_931, native={
            "logical_capacity_rows": 398_080, "host_capacity_rows": 398_208,
            "hot_capacity_rows": 199_040,
        })
        self.assertLess(result["gpu_bytes_per_rank"]["minimum_total"], GPU_BYTES)
        self.assertGreater(result["host_bytes_per_rank"]["minimum"], HOST_BYTES)
        self.assertEqual(result["native_capacity_check"]["status"], "impossible")
        self.assertEqual(result["status"], "impossible")

    def test_b13_t40_floor_pass_is_not_admission_proof(self):
        result = self.check(13, 29_054, layers=40)
        self.assertEqual(result["full_wave_rows"], 384_384)
        self.assertEqual(result["status"], "not_proven")
        self.assertFalse(result["full_admission_verified"])

    def test_resident_and_hot_count_use_distinct_rows(self):
        result = self.check(1, 3584, layers=8)
        self.assertEqual(result["full_wave_rows"], 4096)
        self.assertEqual(result["hot_rows"], 4224)
        self.assertEqual(result["gpu_bytes_per_rank"]["minimum_resident_main"],
                         4224 * 52 * 512)
