import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime import elastic_device as device


class FileHandoffTests(unittest.TestCase):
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
            ]:
                results = device.verify_digests(root, file_handoff=mode)
                self.assertEqual(results.pop("core.py"), "ok")
                self.assertEqual({Path(key).name for key in results}, names)
                self.assertEqual(results["srt/disaggregation/decode.py"], "mismatch")
                self.assertEqual(results["srt/disaggregation/file_handoff.py"], "missing")
            with self.assertRaises(ValueError):
                device.verify_digests(root, file_handoff="unversioned")

    def test_b8_completed_fills_never_publish_partial_wave(self):
        wave = [object() for _ in range(8)]
        scheduler = SimpleNamespace(waiting_queue=[])
        kv = SimpleNamespace(fills=[(None, req) for req in wave], ready=lambda: 3)
        state = SimpleNamespace(st={"file_handoff": "b8"}, kv=kv)
        device.Runtime._release_filled(state, scheduler)
        self.assertEqual(kv.fills, [(None, req) for req in wave[3:]])
        self.assertEqual(scheduler.waiting_queue, [])
        scheduler.waiting_queue.extend(wave)
        kv.ready = lambda: 5
        device.Runtime._release_filled(state, scheduler)
        self.assertEqual(kv.fills, [])
        self.assertEqual(scheduler.waiting_queue, wave)
