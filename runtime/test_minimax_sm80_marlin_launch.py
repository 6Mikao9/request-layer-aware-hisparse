import contextlib
from dataclasses import asdict, replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest
from unittest.mock import patch

from runtime import compat, launch
from runtime.compat import minimax_sm80_marlin_install


_BASE = ["--", "--enable-hisparse", "--tp-size", "4", "--hisparse-config",
         '{"top_k":2048,"device_buffer_size":4096}']


class Sm80MarlinLaunchTests(unittest.TestCase):
    def test_explicit_cli_and_spawn_round_trip(self):
        with TemporaryDirectory() as directory:
            extension = Path(directory) / "fake.so"
            extension.touch()
            argv = ["--sm80-marlin-projections", str(extension), *_BASE]
            plan, upstream, _ = launch.resolve(argv)
            self.assertEqual(plan.sm80_marlin_extension, str(extension.resolve()))
            self.assertFalse(plan.sm80_bf16_projections)
            self.assertEqual(upstream, _BASE[1:])
            with (
                patch.dict(os.environ, {launch.SPAWN_ENV: json.dumps(asdict(plan))}),
                patch.object(launch, "install_for_process") as install,
            ):
                launch.install_spawned_worker()
                install.assert_called_once_with(plan)
            legacy = asdict(plan)
            legacy.pop("sm80_marlin_extension")
            self.assertIsNone(launch.LaunchPlan(**legacy).sm80_marlin_extension)
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    launch.resolve(["--sm80-bf16-projections", *argv])
            with self.assertRaisesRegex(ValueError, "excludes BF16"):
                launch.check_plan(replace(plan, sm80_bf16_projections=True), None)

    def test_default_does_not_use_ambient_opt_in_and_sources_are_pinned(self):
        path = Path(launch.__file__).with_name("compat")
        self.assertEqual(sha256((path / "minimax_sm80.py").read_bytes()).hexdigest(), launch.SM80_SHA256)
        self.assertEqual(sha256((path / "minimax_sm80_marlin.py").read_bytes()).hexdigest(), launch.SM80_MARLIN_SHA256)
        plan, _, _ = launch.resolve(_BASE)
        sglang = ModuleType("sglang")
        sglang.__file__ = __file__
        with (
            patch.dict(os.environ, {"HISPARSE_MINIMAX_SM80_MARLIN": "1", launch.SM80_ENV: "1"}),
            patch.dict(sys.modules, {"sglang": sglang}),
            patch("runtime.hook.verify_sources") as verify,
            patch.object(minimax_sm80_marlin_install, "install") as install,
        ):
            launch.install_for_process(plan)
            verify.assert_called_once()
            install.assert_not_called()
            marlin = replace(plan, sm80_marlin_extension=str(Path(__file__).resolve()))
            launch.install_for_process(marlin)
            install.assert_called_once_with(marlin.sm80_marlin_extension)

    def test_helper_guards_installed_backend_and_restores_environment(self):
        env = {"EKV_MINIMAX_SM80_BF16": "external"}
        adapter = ModuleType("runtime.compat.minimax_sm80")
        adapter.MiniMaxM3Nvfp4Config = type("FakeConfig", (), {})
        original_projection, installed_projection = object(), object()
        adapter.Sm80Projection = original_projection

        def native_install():
            self.assertEqual(os.environ["EKV_MINIMAX_SM80_BF16"], "1")
            self.assertEqual(os.environ["HISPARSE_MINIMAX_SM80_MARLIN"], "1")
            self.assertIs(adapter.Sm80Projection, installed_projection)
            adapter.MiniMaxM3Nvfp4Config._ekv_sm80_patch = True

        adapter.install = native_install
        module = ModuleType("runtime.compat.minimax_sm80_marlin")
        module.load_c_ops = lambda path: {"example": path}
        module.projection_class = lambda **ops: installed_projection
        path = Path(__file__).resolve()
        with (
            patch.dict(os.environ, env, clear=True),
            patch.dict(sys.modules, {module.__name__: module}),
            patch.object(compat, "minimax_sm80", adapter, create=True),
        ):
            config = adapter.MiniMaxM3Nvfp4Config
            config._ekv_sm80_patch = True
            with self.assertRaisesRegex(RuntimeError, "Cannot switch"):
                minimax_sm80_marlin_install.install(path)
            self.assertIs(adapter.Sm80Projection, original_projection)
            config._ekv_sm80_patch = False
            with patch.object(adapter, "install", side_effect=RuntimeError("install error")):
                with self.assertRaisesRegex(RuntimeError, "install error"):
                    minimax_sm80_marlin_install.install(path)
            self.assertIs(adapter.Sm80Projection, original_projection)
            self.assertEqual(dict(os.environ), env)
            minimax_sm80_marlin_install.install(path)
            self.assertEqual(config._hisparse_sm80_marlin_extension, str(path))
            self.assertIs(adapter.Sm80Projection, installed_projection)
            self.assertEqual(dict(os.environ), env)
            minimax_sm80_marlin_install.install(path)
            with self.assertRaisesRegex(RuntimeError, "Cannot switch"):
                minimax_sm80_marlin_install.install(Path(launch.__file__))
