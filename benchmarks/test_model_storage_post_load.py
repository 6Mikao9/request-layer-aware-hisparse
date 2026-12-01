import contextlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks import model_storage_post_load as audit
from benchmarks.test_model_storage_audit import FakeModel, Tensor


class PostLoadModel(FakeModel):
    def parameters(self):
        return iter((Tensor(139024), Tensor(0, size=0)))


class PostLoadStorageTests(unittest.TestCase):
    def test_receipt_uses_model_device_and_deduped_metadata_after_load(self):
        module = ModuleType(audit._TARGET)
        returned = object()

        class ModelRunner:
            def load_model(self, mode, *, failure=False):
                self.model = PostLoadModel()
                self.mode = mode
                if failure:
                    raise RuntimeError("load failed")
                return returned

        module.ModelRunner = ModelRunner
        module.get_parallel = lambda: SimpleNamespace(tp_rank=1)
        module.torch = SimpleNamespace(distributed=SimpleNamespace(
            is_initialized=lambda: True, get_rank=lambda: 5,
        ))
        with TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {audit._TARGET: module, "torch": None}))
            stack.enter_context(patch.dict(os.environ, {audit.ENV: directory}))
            audit.install_import_hook()
            audit.install_import_hook()
            runner = ModelRunner()
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                runner.load_model("draft", failure=True)
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertIs(runner.load_model("target"), returned)
            self.assertEqual(runner.mode, "target")
            (report,) = Path(directory).iterdir()
            (row,) = report.read_text(encoding="utf-8").splitlines()
        data = json.loads(row)
        self.assertEqual((data["rank"], data["tp_rank"], data["device"]), (5, 1, 2))
        self.assertEqual(data["unique_registered_cuda_storage_bytes"], 160)
        self.assertNotIn("139024", row)

    def test_hook_registration_is_opt_in_and_does_not_import_torch_or_sglang(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(sys, "meta_path", []),
            patch.dict(sys.modules, {"torch": None, "sglang": None}),
        ):
            sys.modules.pop(audit._TARGET, None)
            audit.install_import_hook()
            self.assertEqual(sys.meta_path, [])
            os.environ[audit.ENV] = "private"
            audit.install_import_hook()
            audit.install_import_hook()
            (finder,) = sys.meta_path
            self.assertIsNone(finder.find_spec("unrelated"))
            self.assertNotIn(audit._TARGET, sys.modules)
