from copy import deepcopy
import unittest

from benchmarks.minimax_microbatch_contract import validate_dispatch


class SplitAttentionDispatchTest(unittest.TestCase):
    def setUp(self):
        self.requests = ("req0", "req1", "req2")
        self.collectives = [[0, "attention_reduce", [3, 64]], [0, "ffn_reduce", [3, 64]]]
        self.rows = [
            dict(rank=rank, step=step, actual_batch=3, graph_bucket=3, graph_replayed=True,
                 rejoined_requests=list(self.requests), collectives=deepcopy(self.collectives),
                 partitions=[dict(requests=["req0"], req_slots=[rank + 1]),
                             dict(requests=["req1", "req2"], req_slots=[rank + 5, rank + 9])])
            for rank in range(4) for step in (33, 34)
        ]

    def check(self, rows):
        return validate_dispatch(self.requests, rows, tp=4, steps=(33, 34),
                                 split_at=1, collectives=self.collectives)

    def test_rank_local_slots_and_uneven_split(self):
        self.assertEqual(self.check(reversed(self.rows))["split_sizes"], [1, 2])

    def test_wrong_rank_or_step_coverage_fails(self):
        for rows, pattern in (
            (self.rows[:-1], "incomplete"),
            ([*self.rows, self.rows[0]], "duplicate"),
            ([dict(self.rows[0], step=33.0), *self.rows[1:]], "unexpected"),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.check(rows)

    def test_wrong_collective_order_and_reassembly_fail(self):
        for changes, pattern in (
            (dict(collectives=list(reversed(self.collectives))), "collective"),
            (dict(rejoined_requests=list(reversed(self.requests))), "original order"),
            (dict(graph_replayed=False), "Graph"),
            (dict(graph_bucket=4), "Graph"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, pattern):
                self.check([dict(self.rows[0], **changes), *self.rows[1:]])

    def test_cross_microbatch_slot_alias_fails(self):
        rows = deepcopy(self.rows)
        rows[0]["partitions"][1]["req_slots"][0] = rows[0]["partitions"][0]["req_slots"][0]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.check(rows)

    def test_request_slot_cannot_move_mid_window(self):
        rows = deepcopy(self.rows)
        rows[0]["partitions"][0]["req_slots"][0] = 100
        with self.assertRaisesRegex(ValueError, "ownership changed"):
            self.check(rows)
