import importlib.util
import sys
import types
import unittest
from unittest.mock import patch

from benchmarks import startup_memory_audit as audit


class StartupMemoryAuditTests(unittest.TestCase):
    def test_disabled_import_and_install_do_not_bind_or_snapshot(self):
        finder = list(sys.meta_path)
        with patch.dict("os.environ", {"HISPARSE_MEMORY_AUDIT_STOP_BEFORE_WEIGHTS": "1"}, clear=True):
            with patch.object(audit, "memory_snapshot") as snapshot:
                spec = importlib.util.spec_from_file_location("_standalone_startup_audit", audit.__file__)
                fresh = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(fresh)
                fresh.install()
                audit.install()
        snapshot.assert_not_called()
        self.assertEqual(sys.meta_path, finder)

    def test_install_is_opt_in_and_idempotent(self):
        with patch.object(sys, "meta_path", list(sys.meta_path)):
            with patch.dict("os.environ", {"HISPARSE_MEMORY_AUDIT_DIR": "private"}, clear=True):
                audit.install()
                first = sys.meta_path[0]
                audit.install()
            self.assertIsInstance(first, audit.Finder)
            self.assertEqual(sum(isinstance(item, audit.Finder) for item in sys.meta_path), 1)

    def test_parallel_bootstrap_observes_only_after_device_selection(self):
        module = types.ModuleType("sglang.srt.distributed.bootstrap")
        events = []

        def init_parallel_runtime():
            events.append("select_device")
            module._init_parallel_groups(group_desc="tp")
            return "initialized"

        def init_groups(*, group_desc):
            self.assertEqual(group_desc, "tp")
            events.append("init_groups")

        module.init_parallel_runtime = init_parallel_runtime
        module._init_parallel_groups = init_groups
        with patch.object(audit, "memory_snapshot", side_effect=lambda stage, *args: events.append(stage)):
            audit.bind(module)
            self.assertEqual(module.init_parallel_runtime(), "initialized")
        self.assertEqual(events, [
            "select_device",
            "sglang.bootstrap._init_parallel_groups[tp].before",
            "init_groups",
            "sglang.bootstrap._init_parallel_groups[tp].after",
            "sglang.bootstrap.init_parallel_runtime.after",
        ])

    def test_runner_does_not_observe_before_in_constructor_device_selection(self):
        module = types.ModuleType("sglang.srt.model_executor.model_runner")
        events = []

        class ModelRunner:
            def __init__(self):
                events.append("select_device")
                self.load_model()

            def load_model(self):
                events.append("load_weights")

        module.ModelRunner = ModelRunner
        with patch.object(audit, "memory_snapshot", side_effect=lambda stage, *args: events.append(stage)):
            audit.bind(module)
            ModelRunner()
        self.assertEqual(events[0], "select_device")
        self.assertTrue(any(stage.endswith("load_model.before") for stage in events[1:]))

    def test_preserves_args_return_and_model_and_stops_before_weights_on_request(self):
        module = types.ModuleType("vllm.v1.worker.gpu_model_runner")
        loaded_model, returned = object(), object()
        loads = []

        class GPUModelRunner:
            def load_model(self, variant, *, load_dummy_weights):
                loads.append((variant, load_dummy_weights))
                self.model = loaded_model
                return returned

        module.GPUModelRunner = GPUModelRunner
        runner = GPUModelRunner()
        with patch.object(audit, "memory_snapshot") as snapshot:
            audit.bind(module)
            audit.bind(module)
            with patch.dict("os.environ", {}, clear=True):
                self.assertIs(runner.load_model("fp4", load_dummy_weights=False), returned)
            self.assertEqual(loads, [("fp4", False)])
            self.assertEqual(snapshot.call_count, 2)
            snapshot.assert_called_with(module.__name__ + ".load_model.after", loaded_model)

            snapshot.reset_mock()
            with patch.dict("os.environ", {"HISPARSE_MEMORY_AUDIT_STOP_BEFORE_WEIGHTS": "1"}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "^MEMORY_AUDIT_EXPECTED_STOP_BEFORE_WEIGHTS$"):
                    runner.load_model("never", load_dummy_weights=True)
            self.assertEqual(loads, [("fp4", False)])
            snapshot.assert_called_once_with(module.__name__ + ".load_model.before")
