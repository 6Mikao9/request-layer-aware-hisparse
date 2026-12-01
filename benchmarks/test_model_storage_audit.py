import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from benchmarks.model_storage_audit import memory_snapshot


class Tensor:
    dtype = "torch.bfloat16"
    shape = (4, 4)

    def __init__(self, pointer, size=32, device=2):
        self.device = SimpleNamespace(type="cuda", index=device)
        self._pointer = pointer
        self._size = size

    def untyped_storage(self):
        return self

    def data_ptr(self):
        return self._pointer

    def nbytes(self):
        return self._size


class PackedKernel:
    pass


class QuantMethod:
    kernel = PackedKernel()


class FakeModel:
    def named_modules(self, *, remove_duplicate):
        assert not remove_duplicate
        layer = SimpleNamespace(quant_method=QuantMethod())
        return [("", self), ("embed_tokens", layer), ("lm_head", layer)]

    def named_parameters(self, *, remove_duplicate):
        assert not remove_duplicate
        return [
            ("embed_tokens.weight", Tensor(139024)),
            ("lm_head.weight", Tensor(139024)),
            ("other_rank", Tensor(87687, device=3)),
            ("empty", Tensor(0, size=0)),
        ]

    def named_buffers(self, *, remove_duplicate):
        assert not remove_duplicate
        return [("buffer_alias", Tensor(139024)), ("workspace", Tensor(246810, size=128))]


class ModelStorageAuditTests(unittest.TestCase):
    def test_disabled_ignores_explicit_directory_and_dependencies(self):
        with patch.dict("os.environ", {}, clear=True), patch.dict(sys.modules, {"torch": None}):
            self.assertIsNone(memory_snapshot("before", output_dir="unused"))

    def test_uninitialized_never_queries_model_or_device(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False))
            with patch.dict("os.environ", {"HISPARSE_MEMORY_AUDIT_DIR": directory}), patch.dict(sys.modules, {"torch": fake}):
                row = memory_snapshot("before", model=object())
            self.assertFalse(row["cuda_initialized"])
            self.assertIsNone(row["device"])
            self.assertNotIn("allocated_bytes", row)

    def test_accounts_unique_local_storage_and_appends_metadata_only(self):
        def counter(device):
            self.assertEqual(device, 2)
            return 32

        fake = SimpleNamespace(cuda=SimpleNamespace(
            is_initialized=lambda: True,
            current_device=lambda: 2,
            mem_get_info=lambda device: (counter(device), 256),
            memory_allocated=counter,
            memory_reserved=counter,
        ))
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("os.environ", {"HISPARSE_MEMORY_AUDIT_DIR": directory}), patch.dict(sys.modules, {"torch": fake}):
                memory_snapshot("before")
                row = memory_snapshot("loaded", FakeModel())
            (report,) = Path(directory).glob("model-storage-*.jsonl")
            content = report.read_text(encoding="utf-8")
            self.assertEqual([json.loads(line)["stage"] for line in content.splitlines()], ["before", "loaded"])
        self.assertEqual(row["unique_registered_cuda_storage_bytes"], 160)
        self.assertEqual(row["free_bytes"], 32)
        groups = {group["category"]: group for group in row["groups"]}
        embed = groups["embedding_head"]
        self.assertEqual((embed["bytes"], embed["storages"], embed["tensor_references"]), (32, 1, 3))
        self.assertEqual(embed["example_name"], "embed_tokens.weight")
        self.assertTrue(embed["quant_method_class"].endswith(".QuantMethod"))
        self.assertTrue(embed["kernel_class"].endswith(".PackedKernel"))
        self.assertEqual(groups["other"]["kind"], "buffer")
        self.assertNotIn("139024", content)
        self.assertNotIn("other_rank", content)
