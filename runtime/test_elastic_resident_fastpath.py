"""A resident graph must use a coherent cache view, store address and swap bypass."""
import types
import unittest
from unittest.mock import patch

import torch

from runtime import elastic_config as ec, elastic_device as dev, elastic_kv as kv


def runtime(enabled=True, level=0, always=()):
    rt = dev.Runtime.__new__(dev.Runtime)
    rt.cfg = ec.parse({"schema": ec.SCHEMA, "model": "minimax_m3", "mode": "smooth",
                       "layers": {"eviction_order": [[0]], "always_offload": list(always)},
                       "features": {"resident_fastpath": enabled}}).resolve((0, 1))
    rt.mode, rt.level, rt.capture_level, rt.capture_route = "smooth", level, None, None
    rt.fill_job, rt.decoding = None, False
    return rt


class ResidentGraphTests(unittest.TestCase):
    def tearDown(self):
        dev._STATE = None

    def test_key_stays_generic_until_backfill_is_committed(self):
        rt = runtime()
        resident = ("hisparse-elastic-smooth", "resident", 8)
        generic = ("hisparse-elastic-smooth", "generic", 8)
        self.assertEqual(rt.graph_key(8), resident)
        rt.level = 1
        self.assertEqual(rt.graph_key(8), generic)
        rt.fill_job = object()
        rt.level = 0  # Even an intermediate level publication must not release unfinished copies.
        self.assertEqual(rt.graph_key(8), generic)
        rt.fill_job = None
        self.assertEqual(rt.graph_key(8), resident)
        self.assertEqual(runtime(False).graph_key(8), 8)
        self.assertEqual(runtime(always=(1,)).graph_key(8), 8)

    def test_capture_override_and_restore_on_success_or_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                rt, calls, maps = runtime(level=1), [], []
                rt.logical = types.SimpleNamespace(a=types.SimpleNamespace(page_size=128), tokens=lambda: 8192)
                rt.hot = types.SimpleNamespace(tokens=lambda: 4096)
                rt.memory = types.SimpleNamespace(resize=lambda **kw: maps.append(kw))
                rt._stale = lambda: {0: 0}
                rt.kv = types.SimpleNamespace(live={}, fills=[], publish_stale=lambda v: calls.append(("publish", v)))

                def capture(runner):
                    calls.append((rt.graph_key(8), rt.layer_mode(0)))
                    if fail and rt.capture_route == "resident":
                        raise RuntimeError("capture failure")

                rt.st = {"stock_capture": capture}
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "capture failure"):
                        rt.precapture_smooth(None)
                else:
                    rt.precapture_smooth(None)
                self.assertEqual(calls[:2], [(("hisparse-elastic-smooth", "generic", 8), kv.OFFLOADED),
                                            (("hisparse-elastic-smooth", "resident", 8), kv.RESIDENT)])
                self.assertEqual(maps[-1], dict(tokens=8192, hot_rows=4096,
                                               offloaded=frozenset({0}), keep_stale=False))
                self.assertIsNone(rt.capture_route)
                self.assertIsNone(rt.capture_level)
                self.assertEqual(rt.level, 1)
                with self.assertRaisesRegex(RuntimeError, "captured once"):
                    rt.precapture_smooth(None)

    def test_live_requests_forbid_destructive_recapture(self):
        rt = runtime()
        rt.kv = types.SimpleNamespace(live={0: 4096}, fills=[])
        with self.assertRaisesRegex(RuntimeError, "before any live"):
            rt.precapture_smooth(None)

    def test_minimax_fast_graph_bypasses_store_selection_swap_and_merge(self):
        calls, rt = [], runtime()
        rt.kv = types.SimpleNamespace(index={0: 0},
            store_rows=lambda i, rows: calls.append("store_route") or rows + 10,
            smooth_select=lambda *a, **kw: calls.append("select") or (a[3], a[3], a[3]),
            merge=lambda swap, rows, reads: calls.append("merge") or swap)
        full = torch.arange(30)
        views = {(0, p): dict(full=full, resident=full[10:], hot=full[:10]) for p in ("k", "v")}
        state = dict(runtime=rt, views=views, eligible=(0,), patched=[])
        dev._STATE = state
        self.addCleanup(dev._restore, state)

        class Backend:
            block_size_k = 1

            def _hisparse_swap_in_blocks(self, batch, selected, layer):
                calls.append("swap")
                return selected

            def forward_decode(self, batch, selected):
                target = dev._store_target(0, torch.tensor([2]))
                cache = dev._view(0, "k")
                swap = self._hisparse_swap_in_blocks(batch, selected, 0)
                return target, cache, swap

        backend = types.SimpleNamespace(MiniMaxSparseAttnBackend=Backend)
        ops = types.ModuleType("mock_minimax_sparse")
        prefill = lambda *a, **kw: None
        prefill.__module__ = ops.__name__
        setattr(ops, dev.PREFILL, prefill)
        def load(name):
            return backend if name.endswith("minimax_sparse_backend") else ops
        with patch.object(dev.importlib, "import_module", side_effect=load):
            dev._minimax_backend(state, torch)
        batch = types.SimpleNamespace(req_pool_indices=torch.tensor([0]), seq_lens=torch.tensor([8]))
        target, cache, swapped = Backend().forward_decode(batch, torch.tensor([[1, 2]]))
        self.assertEqual(calls, [])
        self.assertEqual(target[1], "resident")
        self.assertEqual(target[0].tolist(), [2])
        self.assertIs(cache, views[0, "k"]["resident"])
        self.assertIsNone(swapped)
        rt.level = 1
        target, cache, swapped = Backend().forward_decode(batch, torch.tensor([[1, 2]]))
        self.assertEqual(calls, ["store_route", "select", "swap", "merge"])
        self.assertEqual(target[1], "full")
        self.assertIs(cache, full)
        self.assertIsNotNone(swapped)

    def test_feature_rejects_unvalidated_model_or_mode(self):
        for model, mode in (("dsa", "smooth"), ("deepseek_v4", "smooth"), ("minimax_m3", "steady")):
            with self.subTest(model=model, mode=mode), self.assertRaisesRegex(ValueError, "minimax_m3 smooth"):
                ec.parse({"schema": ec.SCHEMA, "model": model, "mode": mode,
                          "layers": {"eviction_order": []}, "features": {"resident_fastpath": True}})


if __name__ == "__main__":
    unittest.main()
