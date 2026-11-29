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


if __name__ == "__main__":
    unittest.main()
