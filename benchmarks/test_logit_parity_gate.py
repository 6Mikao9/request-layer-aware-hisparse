from dataclasses import replace
import unittest

from benchmarks.logit_parity_gate import Row, compare


class LogitParityGateTest(unittest.TestCase):
    def setUp(self):
        self.first = Row("sample", "request", 1, "1" * 64, 0, 0, [5, 1, 0, -9])
        self.second = replace(self.first, step=2, prefix_sha256="2" * 64)
        self.expected = {
            (row.sample, row.request, row.step): row.prefix_sha256
            for row in (self.first, self.second)
        }
        self.replicated = [
            replace(row, rank=rank)
            for row in (self.first, self.second)
            for rank in range(2)
        ]
        self.sharded = [
            replace(row, rank=rank, vocab_start=start, scores=row.scores[start:start + 2])
            for row in (self.second, self.first)
            for rank, start in ((0, 2), (1, 0))
        ]

    def run_gate(self, candidate, *, bitwise=False):
        return compare(self.replicated, candidate, expected=self.expected,
                       tp=2, vocab_size=4, require_bitwise=bitwise)

    def test_replica_deduplication_and_shard_assembly(self):
        result = self.run_gate(self.sharded, bitwise=True)
        self.assertTrue(result["passes_logit_gate"])
        self.assertEqual(result["compared_values"], 8)
        self.assertEqual(result["abs_error_histogram_counts"], [8, 0, 0, 0, 0, 0, 0])

    def test_lowest_logit_error_fails_with_same_argmax_and_small_mean(self):
        candidate = self.sharded.copy()
        candidate[0] = replace(candidate[0], scores=[0, -9.002])
        result = self.run_gate(candidate)
        self.assertFalse(result["passes_logit_gate"])
        self.assertEqual(result["argmax_mismatch_rows"], 0)
        self.assertLess(result["mean_abs_error"], 1e-3)
        self.assertGreater(result["max_abs_error"], 1e-3)
        self.assertEqual(result["abs_error_histogram_counts"][-1], 1)

    def test_small_finite_drift_and_optional_float32_bitwise(self):
        candidate = self.sharded.copy()
        candidate[0] = replace(candidate[0], scores=[0, -9.0001])
        self.assertTrue(self.run_gate(candidate)["passes_logit_gate"])
        self.assertFalse(self.run_gate(candidate, bitwise=True)["passes_logit_gate"])

    def test_argmax_can_change_even_within_tolerance(self):
        tie = replace(self.first, scores=[5, 5, 0, -9])
        ref = [tie, replace(tie, rank=1)]
        changed = replace(tie, scores=[5, 5.0001, 0, -9])
        result = compare(ref, [changed, replace(changed, rank=1)],
                         expected={("sample", "request", 1): "1" * 64}, tp=2, vocab_size=4)
        self.assertLess(result["max_abs_error"], 1e-3)
        self.assertEqual(result["argmax_mismatch_rows"], 1)
        self.assertFalse(result["passes_logit_gate"])

    def test_rejects_wrong_prefix_missing_step_rank_duplicates_and_nonfinite(self):
        for candidate, message in (
            ([replace(self.sharded[0], step=2.0), *self.sharded[1:]], "row key"),
            ([replace(self.replicated[0], step=True), *self.replicated[1:]], "row key"),
            (self.sharded[:2], "missing teacher rows"),
            (self.sharded[:-1], "missing TP rank"),
            (self.sharded + self.sharded[:1], "duplicate rank"),
            ([replace(self.sharded[0], prefix_sha256="3" * 64), *self.sharded[1:]], "consumed-prefix"),
            ([replace(self.sharded[0], scores=[0, float("inf")]), *self.sharded[1:]], "nonfinite"),
            ([replace(self.sharded[0], scores=[0, -9, 70]), *self.sharded[1:]], "padded vocabulary"),
            ([replace(self.sharded[0], vocab_start=1), *self.sharded[1:]], "gap or overlap"),
            ([replace(self.replicated[0], scores=[5, 1, 0, -8]), *self.replicated[1:]], "replicated"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.run_gate(candidate)
