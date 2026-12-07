import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime import elastic_device as device


class FileHandoffTests(unittest.TestCase):
    def test_padding_overlay_is_explicit_and_hash_pinned(self):
        path = device.MINIMAX_PADDING_SOURCE
        old, new = b"original", b"recognized padding fix"
        with tempfile.TemporaryDirectory() as temp, patch.object(
            device, "elastic_digests", side_effect=lambda: {path: hashlib.sha256(old).hexdigest()}
        ), patch.object(device, "MINIMAX_PADDING_SHA", hashlib.sha256(new).hexdigest()):
            root = Path(temp)
            target = root / path
            target.parent.mkdir(parents=True)
            target.write_bytes(new)
            self.assertEqual(device.verify_digests(root)[path], "mismatch")
            self.assertEqual(device.verify_digests(root, minimax_padding_safety="v1")[path], "ok")
            target.write_bytes(new + b"unexpected")
            self.assertEqual(device.verify_digests(root, minimax_padding_safety="v1")[path], "mismatch")
            with self.assertRaises(ValueError):
                device.verify_digests(root, minimax_padding_safety="unversioned")

    def test_receiver_set_extends_core_and_rejects_mixed_helpers(self):
        core = {"core.py": hashlib.sha256(b"core").hexdigest()}
        with tempfile.TemporaryDirectory() as temp, patch.object(
            device, "elastic_digests", side_effect=lambda: dict(core)
        ):
            root = Path(temp)
            (root / "core.py").write_bytes(b"core")
            directory = root / "srt/disaggregation"
            directory.mkdir(parents=True)
            (directory / "decode.py").write_bytes(b"wrong variant")
            for mode, names in [
                ("1", {"decode.py", "file_handoff.py"}),
                ("b8", {"decode.py", "file_handoff.py", "import_wave.py", "import_replay.py"}),
                ("b8-overlap-tp8", {"decode.py", "file_handoff.py", "import_wave.py", "import_replay.py"}),
                ("b8-overlap-tp4", {"decode.py", "file_handoff.py", "import_wave.py", "import_replay.py"}),
            ]:
                results = device.verify_digests(root, file_handoff=mode)
                self.assertEqual(results.pop("core.py"), "ok")
                self.assertEqual({Path(key).name for key in results}, names)
                self.assertEqual(results["srt/disaggregation/decode.py"], "mismatch")
                self.assertEqual(results["srt/disaggregation/file_handoff.py"], "missing")
            with self.assertRaises(ValueError):
                device.verify_digests(root, file_handoff="unversioned")

    def test_b8_completed_fills_never_publish_partial_wave(self):
        for variant in ("b8-overlap-tp8", "b8-overlap-tp4"):
            with self.subTest(variant=variant):
                wave = [object() for _ in range(8)]
                scheduler = SimpleNamespace(waiting_queue=[])
                kv = SimpleNamespace(fills=[(None, req) for req in wave], ready=lambda: 3)
                state = SimpleNamespace(st={"file_handoff": variant}, kv=kv)
                device.Runtime._release_filled(state, scheduler)
                self.assertEqual(kv.fills, [(None, req) for req in wave[3:]])
                self.assertEqual(scheduler.waiting_queue, [])
                scheduler.waiting_queue.extend(wave)
                kv.ready = lambda: 5
                device.Runtime._release_filled(state, scheduler)
                self.assertEqual(kv.fills, [])
                self.assertEqual(scheduler.waiting_queue, wave)
