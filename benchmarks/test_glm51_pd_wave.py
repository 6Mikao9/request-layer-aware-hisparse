import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from benchmarks.glm51_pd_wave import body, compact, freeze, verify_d, REVISION
from runtime.virtual_pd_glm51_wave import Barrier


class WaveTests(unittest.TestCase):
    def test_freeze_and_real_decode_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "rows"
            rows = [
                {
                    "source_tag": str(i // 2),
                    "split": "validation" if i else "train",
                    "input_ids": [i, 1, 9],
                }
                for i in range(5)
            ]
            path.write_text("\n".join(map(json.dumps, rows)))
            out = root / "wave.json"
            freeze(path, out, REVISION, 2, 3, 4)
            w = json.loads(out.read_bytes())
            self.assertEqual(len(w["requests"]), 2)
            d = body(w, "D")
            self.assertEqual(d["sampling_params"]["max_new_tokens"], 513)
            self.assertNotIn("bootstrap_host", body(w, "ref"))
            self.assertEqual(body(w, "P")["rid"], d["rid"])

    def test_normal_waiting_queue_and_different_order(self):
        gate = Barrier(["a", "b"])
        q = [
            NS(rid=rid, kv=NS(req_pool_idx=i), output_ids=[7])
            for i, rid in enumerate(("b", "a"))
        ]
        partial = q[:1]
        self.assertEqual(gate.ordered(partial), [])
        self.assertEqual(gate.ordered(partial), [])
        self.assertEqual(len(partial), 1)
        self.assertEqual(gate.ordered(q), q[::-1])
        with self.assertRaises(ValueError):
            gate.ordered([q[0], q[0]])

    def test_all_ranks_compare_independent_suffix(self):
        outputs = [
            {
                "rid": "r",
                "count": 513,
                "decode_count": 512,
                "first": 3,
                "sha256": hashlib.sha256(compact([7] * 512)).hexdigest(),
            }
        ]
        ranks = [
            dict(
                rank=i,
                gpu_uuid=f"GPU-{i}",
                native_overlap=True,
                hisparse=True,
                real_B=1,
                returned_graphs=513,
                start_ordinal=33,
                stop_ordinal_exclusive=161,
                cuda_elapsed_ms=7,
                host_elapsed_ms=9,
                outputs=outputs,
            )
            for i in range(8)
        ]
        self.assertEqual(
            verify_d({"requests": outputs}, ranks, outputs, outputs, "D")[
                "actual_batch"
            ],
            1,
        )
        with self.assertRaises(ValueError):
            verify_d({"requests": outputs}, ranks, [{}], outputs, "D")
        ranks[-1]["real_B"] = 8
        with self.assertRaises(ValueError):
            verify_d({"requests": outputs}, ranks, outputs, outputs, "D")
