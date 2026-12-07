from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from benchmarks.virtual_pd_minimax_b8 import compare_reference, configure, select_wave


class BatchImport(unittest.TestCase):
    def test_command_and_subset(self):
        base = Namespace(command=lambda a, arm: ["stock", "--model-path", "/m", "--cuda-graph-config", "{}"],
                         environment=lambda *args: {"PYTHONPATH": "/overlay"})
        configure(base, Path("elastic.json"), "0,1,2,3,4,5,6,7")
        self.assertIn("runtime.launch", base.command(None, "import"))
        self.assertEqual(base.environment()["HISPARSE_MINIMAX_FILE_HANDOFF"], "b8")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "completed.jsonl").write_text("{}\n" * 9)
            paths = [root / str(i) / "manifest.json" for i in range(9)]
            selected = [p.parent.name for p in reversed(paths[1:])]
            self.assertEqual(select_wave(lambda r, n: paths, selected)(root, 8), paths[1:][::-1])

    def test_later_token_divergence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref, candidate = root / "ref", root / "candidate"
            wave = [dict(sha=str(i), rid=str(i), first=11) for i in range(8)]
            rows = [dict(meta_info=dict(id=str(i), output_token_logprobs=[[0., 11]] * 8)) for i in range(8)]
            for d in (ref, candidate):
                d.mkdir()
                (d / "wave.json").write_text(json.dumps(wave))
                (d / "private-response.json").write_text(json.dumps(rows))
            (ref / "plan.json").write_text(json.dumps(dict(cmd=["elastic_kv.launch"])))
            (ref / "complete.json").write_text(json.dumps(dict(actual_graph_replay=dict(returned_replays=56))))
            compare_reference(candidate, ref)
            rows[1]["meta_info"]["output_token_logprobs"][3] = [0., 12]
            (candidate / "private-response.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "differ"):
                compare_reference(candidate, ref)


class ColdBoundary(unittest.TestCase):
    def test_array_boundary_and_cold_slot_receipt(self):
        from array import array
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from benchmarks.virtual_pd_minimax_b8 import COLD_HELPER
        import os
        module = dict(Path=Path, json=json, os=os)
        exec(COLD_HELPER, module)
        class Slots:
            ndim = 3
            shape = (60, 4, 4224)
            cold = True

            def __getitem__(self, index):
                if index != (slice(None), 2, slice(None, 4096)):
                    raise AssertionError("incorrect cold slot range")
                return self

            def __eq__(self, value):
                if value != -1:
                    raise AssertionError("incorrect slot sentinel")
                return self

            def all(self):
                return self.cold

        tokens = Slots()
        coord = NS(device_buffer_size=4096, _skip_first_backup=[False, False, True],
                   req_device_buffer_tokens=tokens)
        req = NS(kv=NS(kv_committed_len=8248), output_ids=array("q", [91]))
        args = (NS(disagg_decode_transfer_queue=NS(tp_rank=7)), coord, req, {"length":8248,"first":91}, 2)
        self.assertNotEqual(req.output_ids, [91])
        module["check_cold"](*args)
        for reason in ("boundary_token_value", "historical_slots_cold"):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MM_WAVE_EVENTS=tmp):
                req.output_ids[0] = 7 if reason == "boundary_token_value" else 91
                tokens.cold = reason != "historical_slots_cold"
                with self.assertRaisesRegex(RuntimeError, reason):
                    module["check_cold"](*args)
                receipt = json.loads((Path(tmp) / "rejected-cold-rank-7.json").read_text())
                self.assertEqual(receipt["reason"], reason)

if __name__ == "__main__":
    unittest.main()

