from copy import deepcopy
import unittest

from benchmarks.logit_parity_gate import Row
from benchmarks.topk_parity_gate import compare, qualify


class TopKGateTest(unittest.TestCase):
    def setUp(self):
        self.position = dict(sample="wave", request="request", step=3,
                             prefix_sha256="a" * 64)
        second = dict(self.position, step=4, prefix_sha256="b" * 64)
        self.plan = {
            "tp": 2, "vocab_size": 4,
            "rows": [
                dict(position, visible_tokens=257,
                     expected_valid_counts={"index_selected": 2, "attention_consumed": 2})
                for position in (self.position, second)
            ],
            "stages": {
                "index_selected": dict(unit="block", block_size=128, width=3,
                                       padding_id=-1, layers={"4": {"0": [0], "1": [0]}}),
                "attention_consumed": dict(unit="token", block_size=128, width=3,
                                           padding_id=-1, layers={"4": {"0": [0], "1": [1]}}),
            },
        }
        self.rows = [
            dict(position, stage=stage, layer=4, rank=rank, local_head=0,
                 global_head=0 if stage == "index_selected" else rank,
                 logical_ids=[2, 1, -1] if stage == "index_selected" else [256, 128, -1])
            for position in (self.position, second)
            for stage in self.plan["stages"]
            for rank in range(2)
        ]

    def check(self, rows):
        return compare(self.rows, rows, plan=self.plan)

    def test_identical_and_order_independent_row_delivery(self):
        result = self.check(reversed(self.rows))
        self.assertTrue(result["passes_topk_gate"])
        self.assertEqual(result["stages"]["index_selected"]["rows"], 4)

    def test_order_and_set_errors_distinguished(self):
        rows = deepcopy(self.rows)
        rows[0]["logical_ids"] = [1, 2, -1]
        rows[2]["logical_ids"] = [256, 127, -1]
        result = self.check(rows)
        self.assertFalse(result["passes_topk_gate"])
        index = result["stages"]["index_selected"]
        attention = result["stages"]["attention_consumed"]
        self.assertEqual(index["order_only_rows"], 1)
        self.assertEqual(index["min_jaccard"], 1)
        self.assertEqual(attention["symmetric_difference_total"], 2)
        self.assertAlmostEqual(attention["min_jaccard"], 1 / 3)

    def test_invalid_ids_fail_even_if_both_captures_agree(self):
        rows = deepcopy(self.rows)
        rows[0]["logical_ids"] = [3, 1, 1]
        rows[2]["logical_ids"] = [-1, 256, 257]
        rows[3]["logical_ids"] = [-1, -1, -1]
        result = compare(rows, rows, plan=self.plan)
        self.assertFalse(result["passes_topk_gate"])
        self.assertEqual(result["stages"]["index_selected"]["reference_issues"]["duplicate_ids"], 1)
        issues = result["stages"]["attention_consumed"]["reference_issues"]
        self.assertEqual(issues["illegal_ids"], 1)
        self.assertEqual(issues["non_padding_after_padding"], 1)
        self.assertEqual(issues["empty_selection_rows"], 1)

    def test_missing_duplicate_wrong_head_and_prefix_fail(self):
        for rows, error in (
            (self.rows[:-1], "incomplete"),
            ([*self.rows, self.rows[0]], "duplicate"),
            ([dict(self.rows[0], global_head=90), *self.rows[1:]], "head mapping"),
            ([dict(self.rows[0], prefix_sha256="0" * 64), *self.rows[1:]], "prefix digest"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.check(rows)

    def test_agreed_overpadding_fails_default_and_explicit_counts(self):
        self.plan["rows"][0]["expected_valid_counts"].pop("index_selected")
        rows = deepcopy(self.rows)
        rows[2]["logical_ids"] = [256, -1, -1]
        result = compare(rows, rows, plan=self.plan)
        self.assertFalse(result["passes_topk_gate"])
        self.assertEqual(result["stages"]["index_selected"]["reference_issues"]["wrong_valid_count_rows"], 2)
        self.assertEqual(result["stages"]["attention_consumed"]["candidate_issues"]["wrong_valid_count_rows"], 1)

    def test_key_types_are_checked_before_matching(self):
        for changes in (dict(step=3.0), dict(step=True), dict(sample=3), dict(request=3)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "position key"):
                self.check([dict(self.rows[0], **changes), *self.rows[1:]])

    def test_expected_count_is_bounded_by_visible_units(self):
        self.plan["rows"][0]["expected_valid_counts"]["index_selected"] = 4
        with self.assertRaisesRegex(ValueError, "valid count"):
            self.check(self.rows)

    def test_identical_logits_do_not_excuse_topk_mismatch(self):
        logits = [
            Row(row["sample"], row["request"], row["step"], row["prefix_sha256"],
                rank, 0, [3.0, 1.0, 0.0, -1.0])
            for row in self.plan["rows"] for rank in range(2)
        ]
        altered = [dict(self.rows[0], logical_ids=[1, 2, -1]), *self.rows[1:]]
        result = qualify(logits, logits, self.rows, altered, plan=self.plan, require_bitwise=True)
        self.assertTrue(result["logits"]["passes_logit_gate"])
        self.assertFalse(result["passes_teacher_parity"])
