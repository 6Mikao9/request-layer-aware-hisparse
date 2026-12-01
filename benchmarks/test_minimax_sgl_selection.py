from array import array
import hashlib
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from benchmarks import minimax_sgl_selection as selection


class NativeSelectionTest(unittest.TestCase):
    def test_reused_selection_buffer_and_hash_mapping(self):
        requests = {
            str(i): SimpleNamespace(origin_input_ids=array("i", [i] * 10), kv=SimpleNamespace(req_pool_idx=i))
            for i in range(31)
        }
        entries = [dict(rid=rid, input_sha=hashlib.sha256(
            json.dumps(list(req.origin_input_ids), separators=(",", ":")).encode()).hexdigest())
            for rid, req in requests.items()]
        targets = tuple(entries[i]["input_sha"][:24] for i in (1, 2, 15, 30))
        reused = torch.empty((31, 16), dtype=torch.int32)
        self.addCleanup(selection._banks.clear)
        with TemporaryDirectory() as dest:
            for step in selection.STEPS:
                for rank in range(4):
                    slots = torch.arange(31).roll(rank)
                    batch = SimpleNamespace(batch_size=31, rids=[str(i) for i in slots.tolist()],
                                            seq_lens=torch.full((31,), 10 + step), req_pool_indices=slots)
                    for layer in range(60):
                        reused.fill_(1)
                        reused[2 + rank, 0] = 2 + layer % 4
                        reused[15 + rank, 0] = 2 + rank
                        selection.capture(layer, reused, batch.seq_lens, slots)
                    reused.fill_(-1)
                    selection.export(dest, rank, step, batch, requests)
            rows = selection.analyze(dest, entries, targets)
            self.assertEqual(len(rows), 12)
            self.assertEqual([row["distinct_sets_all_layers_ranks"] for row in rows[:4]], [1, 4, 4, 1])
            self.assertEqual([row["layers_with_rank_disagreement"] for row in rows[:4]], [0, 0, 60, 0])
            self.assertEqual(rows[0]["packed_positions_per_rank"], [1, 2, 3, 4])
            with self.assertRaisesRegex(ValueError, "missing from imported wave"):
                selection.analyze(dest, entries, ("missing",))
            with self.assertRaisesRegex(ValueError, "differ from sealed wave"):
                selection.analyze(dest, entries[:-1], targets)
