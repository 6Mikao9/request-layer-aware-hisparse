from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from benchmarks.minimax_matched_pd_wave import freeze
from benchmarks.pd_checkpoint_manifest import make_manifest
from benchmarks.pd_nsight_window import CaptureWindow


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PdArtifactIdentity(unittest.TestCase):
    def test_relocated_checkpoint_has_identical_manifest_and_tracks_shard_changes(self):
        with TemporaryDirectory() as temp:
            first = Path(temp) / "checkpoint"
            first.mkdir()
            index = {"weight_map": {"k": "1.safetensors", "v": "1.safetensors"}}
            (first / "model.safetensors.index.json").write_text(json.dumps(index))
            (first / "1.safetensors").write_bytes(b"payload")
            before = make_manifest(first)
            second = first.rename(first.parent / "renamed")
            self.assertEqual(before, make_manifest(second))
            self.assertEqual(before["total_bytes"], 7)
            (second / "1.safetensors").write_bytes(b"changed")
            self.assertNotEqual(before, make_manifest(second))

    def test_unfinished_or_modified_capture_never_enters_paired_wave(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            sealed = root / "sealed"
            sealed.mkdir()
            ids = [1, 2]
            h = sha(b"[1,2]")
            rid = "tp4-" + h[:24]
            row = {"split": "validation", "request_alias": "a", "source_tag": "s", "input_ids": ids}
            data = json.dumps(row).encode() + b"\n"
            (sealed / "requests.jsonl").write_bytes(data)
            (sealed / "manifest.json").write_text(json.dumps({"workload_sha256": sha(data)}))
            folder = root / "requests" / rid
            folder.mkdir(parents=True)
            m = {"workload_sha256": sha(data), "input_sha256": h, "source_tag": "s", "request_alias": "a",
                 "prompt_tokens": 2, "index_replicas_equal": True}
            manifest = json.dumps(m).encode()
            (folder / "manifest.json").write_bytes(manifest)
            ledger = json.dumps({"rid": rid, "manifest_sha256": sha(manifest), "prompt_tokens": 2})
            (root / "completed.jsonl").write_text(ledger)
            target = root / "wave"
            with self.assertRaises(ValueError):
                freeze(sealed, root, target, 1, 4, 1, "validation")
            self.assertFalse(target.exists())
            (root / "completed.jsonl").write_text(ledger + "\n")
            self.assertEqual(freeze(sealed, root, target, 1, 4, 1, "validation")["distinct_sources"], 1)
            self.assertEqual(json.loads((target / "vllm-inputs.jsonl").read_text())["input_ids"], ids)
            (folder / "manifest.json").write_bytes(manifest + b" ")
            with self.assertRaisesRegex(ValueError, "differs"):
                freeze(sealed, root, root / "new", 1, 4, 1, "validation")

    def test_profile_has_guard_steps_and_one_owner(self):
        for rank in (0, 1):
            cuda = Mock()
            cuda.nvtx.range.side_effect = lambda name: nullcontext()
            win = CaptureWindow(rank, 3, 5, cuda)
            for step in range(1, 8):
                with win.step(step, 32):
                    pass
            self.assertEqual(cuda.nvtx.range.call_count, 5)
            self.assertEqual(cuda.cudart().cudaProfilerStart.call_count, int(rank == 0))
            self.assertEqual(cuda.cudart().cudaProfilerStop.call_count, int(rank == 0))
