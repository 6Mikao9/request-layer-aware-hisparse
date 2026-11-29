import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from argparse import Namespace
import os
import sys

from benchmarks.virtual_pd_minimax import REPO, bind_elastic, committed


class Commits(unittest.TestCase):
    def test_elastic_receiver_keeps_baseline_and_binds_import(self):
        runner = Namespace(command=lambda a, arm: ["old", "--model-path", "/model"],
                           environment=lambda *args: {"PYTHONPATH": "/receiver"})
        config = REPO / "runtime/fixtures/elastic/minimax_m3_steady.json"
        options = Namespace(elastic_config=config, devices="0,1,2,3,4,5,6,7")
        bind_elastic(runner, options)
        self.assertEqual(runner.command(options, "baseline")[0], "old")
        self.assertEqual(runner.command(options, "import"),
                         [sys.executable, "-u", "-m", "runtime.launch", "--hisparse-elastic-config",
                          str(config.resolve()), "--sm80-bf16-projections", "--", "--model-path", "/model"])
        imported = runner.environment(options, None, None, "manifest", None)
        self.assertEqual(imported["HISPARSE_MINIMAX_FILE_HANDOFF"], "1")
        self.assertEqual(imported["PYTHONPATH"].split(os.pathsep)[0], str(REPO))
    def test_validate_and_reject_changed_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            paths = []
            for i in range(3):
                rid = f"tp4-{i:024x}"
                path = root / "requests" / rid / "manifest.json"
                path.parent.mkdir(parents=True)
                path.write_bytes(b"{}")
                rows.append(dict(rid=rid, manifest_sha256=hashlib.sha256(b"{}").hexdigest()))
                paths.append(path)
            (root / "completed.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(committed(root), paths)
            extra = dict(rid="tp4-" + "f" * 24, manifest_sha256="unused")
            with (root / "completed.jsonl").open("a") as ledger:
                ledger.write("\n" + json.dumps(extra))
            chosen = [row["rid"] for row in reversed(rows)]
            self.assertEqual(committed(root, chosen), paths[::-1])
            paths[1].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                committed(root, chosen)


if __name__ == "__main__":
    unittest.main()
