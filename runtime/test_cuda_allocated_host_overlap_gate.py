import unittest

from runtime import cuda_allocated_host_overlap_gate as gate


class OverlapFixtureTest(unittest.TestCase):
    def test_long_runs_use_distinct_host_rows_without_touching_preheat_guard(self):
        rows = [
            gate._host_location(slot, start + step)
            for step in range(gate.STEPS)
            for slot, start in zip(gate.SLOTS, gate.STARTS, strict=True)
        ]
        self.assertEqual(len(set(rows)), 512)
        self.assertGreater(min(gate.STARTS), gate.HOT)
        self.assertNotIn(0, rows)

    def test_staggered_page_crossings_and_extent(self):
        crossings = [
            [step for step in range(gate.STEPS) if (start + step) % gate.PAGE == 0]
            for start in gate.STARTS
        ]
        self.assertEqual(crossings, [[1, 129], [67, 195]])
        self.assertEqual([gate._watermark(start + gate.STEPS) for start in gate.STARTS],
                         [1024, 1024])
