from datetime import timedelta
import importlib
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from runtime.compat import singleton_nccl


NONMEMBER = object()
TIMEOUT = timedelta(seconds=123)


class Dist:
    def __init__(self, rank):
        self.rank = rank
        self.created = []
        self.destroyed = []

    def get_rank(self):
        return self.rank

    def new_group(self, ranks=None, timeout=None, backend=None, pg_options=None,
                  use_local_synchronization=False, group_desc=None, device_id=None, sort_ranks=True):
        self.created.append((ranks, timeout, backend, pg_options, use_local_synchronization, group_desc, device_id))
        return object() if ranks is None or self.rank in ranks else NONMEMBER

    def destroy_process_group(self, group=None):
        self.destroyed.append(group)


def worker(rank, callback):
    dist = Dist(rank)
    cuda = SimpleNamespace(is_initialized=lambda: True, current_device=lambda: rank)

    def init(backend=None, recovered_rank=False, max_world_size=None, rank_offset=0):
        return callback(dist, backend)

    module = SimpleNamespace(torch=SimpleNamespace(distributed=dist, cuda=cuda),
                             initialize_model_parallel=init, _MODEL_PARALLEL_GROUP_TIMEOUT=TIMEOUT)
    with patch.dict("os.environ", {"HISPARSE_REUSE_SINGLETON_NCCL": "1"}):
        assert singleton_nccl.install(module)
        assert singleton_nccl.install(module)
    return module, dist


def create(dist, label, ranks=(1,), **overrides):
    options = {"backend": "nccl", "timeout": TIMEOUT, "group_desc": label}
    return dist.new_group(ranks, **(options | overrides))


class SingletonNcclTests(unittest.TestCase):
    def test_members_and_nonmembers_preserve_collective_creation_order(self):
        def startup(dist, backend):
            self.assertEqual(backend, "nccl")
            aliases = [create(dist, label) for label in ("attn_cp:device", "moe_dp:device", "pp:device")]
            real_tp = create(dist, "tp:device", ranks=(0, 1))
            gloo = create(dist, "pp:cpu", backend="gloo")
            return aliases, real_tp, gloo

        member, dist = worker(1, startup)
        peer, peer_dist = worker(0, startup)
        peer.torch.cuda = object()
        native = dist.new_group
        groups, tp, gloo = member.initialize_model_parallel("nccl")
        peer_groups, _, _ = peer.initialize_model_parallel("nccl")
        self.assertTrue(all(group is groups[0] for group in groups))
        self.assertTrue(all(group is NONMEMBER for group in peer_groups))
        self.assertEqual(dist.created, peer_dist.created)
        self.assertEqual([call[5] for call in dist.created], ["attn_cp:device", "tp:device", "pp:cpu"])
        self.assertIsNot(tp, groups[0])
        self.assertIsNot(gloo, groups[0])
        self.assertEqual(dist.new_group, native)
        self.assertIsNot(create(dist, "pp:device"), groups[0])
        self.assertIsNot(create(peer_dist, "pp:device", ranks=(0,)), NONMEMBER)

        dist.destroy_process_group(groups[0])
        dist.destroy_process_group(groups[1])
        self.assertEqual(dist.destroyed, [])
        dist.destroy_process_group(groups[2])
        self.assertEqual(dist.destroyed, [groups[0]])
        with self.assertRaisesRegex(RuntimeError, "one model-parallel startup"):
            member.initialize_model_parallel()

    def test_options_and_unlisted_roles_stay_native(self):
        def startup(dist, backend):
            native_variants = [
                create(dist, "pp:device", timeout=timedelta(seconds=99)),
                create(dist, "pp:device", pg_options=object()),
                create(dist, "pp:device", device_id=1),
                create(dist, "pp:device", use_local_synchronization=True),
                create(dist, "expert_extra:device"),
                create(dist, "pp:device", sort_ranks=False),
                create(dist, "pp:device", sort_ranks=False),
            ]
            return create(dist, "pp:device"), create(dist, "self_pp:device"), native_variants

        module, dist = worker(1, startup)
        first, second, variants = module.initialize_model_parallel()
        self.assertIs(first, second)
        self.assertEqual(len(set(variants + [first])), 8)
        self.assertEqual(len(dist.created), 8)
        dist.destroy_process_group()
        dist.destroy_process_group(first)
        self.assertEqual(dist.destroyed, [None, first])

    def test_recovery_rejected_and_failed_startup_restores_new_group(self):
        def startup(dist, backend):
            create(dist, "pp:device")
            raise RuntimeError("startup failed")

        module, dist = worker(1, startup)
        native = dist.new_group
        with self.assertRaisesRegex(RuntimeError, "fixed, unrecovered"):
            module.initialize_model_parallel(recovered_rank=True)
        self.assertEqual(dist.created, [])
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            module.initialize_model_parallel()
        self.assertEqual(dist.new_group, native)

    def test_cuda_device_change_fails_closed(self):
        def startup(dist, backend):
            create(dist, "pp:device")
            create(dist, "self_pp:device")

        module, dist = worker(1, startup)
        native = dist.new_group
        with patch.object(module.torch.cuda, "current_device", side_effect=[1, 0]):
            with self.assertRaisesRegex(RuntimeError, "CUDA device changed"):
                module.initialize_model_parallel()
        self.assertEqual(len(dist.created), 1)
        self.assertEqual(dist.new_group, native)

    def test_disabled_install_does_not_touch_module(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(singleton_nccl.install(object()))
            with patch.object(sys, "meta_path", []) as finders:
                self.assertFalse(singleton_nccl.install_import_hook())
                self.assertEqual(finders, [])

    def test_import_hook_binds_only_after_parallel_state_exec(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            for name in ("sglang", "srt", "distributed"):
                package /= name
                package.mkdir()
                (package / "__init__.py").touch()
            (package / "parallel_state.py").write_text("ready = True\n", encoding="utf-8")
            (package / "other.py").touch()
            with (
                patch.dict(sys.modules, {"torch": None}),
                patch.object(sys, "path", [directory, *sys.path]),
                patch.object(sys, "meta_path", list(sys.meta_path)),
                patch.dict("os.environ", {"HISPARSE_REUSE_SINGLETON_NCCL": "1"}),
                patch.object(singleton_nccl, "install") as bind,
            ):
                for name in tuple(sys.modules):
                    if name == "sglang" or name.startswith("sglang."):
                        del sys.modules[name]
                self.assertTrue(singleton_nccl.install_import_hook())
                first = sys.meta_path[0]
                self.assertTrue(singleton_nccl.install_import_hook())
                self.assertIs(sys.meta_path[0], first)
                self.assertEqual(sys.meta_path.count(first), 1)
                importlib.import_module("sglang.srt.distributed.other")
                bind.assert_not_called()
                real = importlib.import_module("sglang.srt.distributed.parallel_state")
                self.assertTrue(real.ready)
                self.assertIsNone(sys.modules["torch"])
                bind.assert_called_once_with(real)

    def test_existing_module_rebinds_bootstrap_import_and_rejects_built_state(self):
        name = "sglang.srt.distributed.parallel_state"
        boot = ModuleType("sglang.srt.distributed.bootstrap")
        parallel = ModuleType(name)
        parallel.torch = SimpleNamespace(distributed=Dist(0), cuda=object())
        parallel.initialize_model_parallel = lambda: None
        boot.initialize_model_parallel = parallel.initialize_model_parallel
        with (
            patch.dict(sys.modules, {name: parallel, boot.__name__: boot}),
            patch.object(sys, "meta_path", list(sys.meta_path)),
            patch.dict("os.environ", {"HISPARSE_REUSE_SINGLETON_NCCL": "1"}),
        ):
            parallel._TP = object()
            with self.assertRaisesRegex(RuntimeError, "before model-parallel groups"):
                singleton_nccl.install_import_hook()
            parallel._TP = None
            self.assertTrue(singleton_nccl.install_import_hook())
            self.assertIs(boot.initialize_model_parallel, parallel.initialize_model_parallel)
            self.assertTrue(boot.initialize_model_parallel._hisparse_singleton_nccl)
