from contextlib import contextmanager
import importlib
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from runtime import vllm_glm_layer_policy as placement
from runtime import vllm_glm_layer_runtime as route
from runtime import vllm_glm_layer_overlay as overlay


def config(types):
    hf = NS(num_hidden_layers=len(types), model_type="glm_moe_dsa", indexer_types=types,
            kv_lora_rank=512, qk_rope_head_dim=64, index_head_dim=128, index_topk=2048)
    return NS(model_config=NS(hf_text_config=hf, dtype="torch.bfloat16"),
              parallel_config=NS(tensor_parallel_size=4, world_size=4, pipeline_parallel_size=1,
                                 decode_context_parallel_size=1, prefill_context_parallel_size=1),
              speculative_config=None, cache_config=NS(cache_dtype="bfloat16", enable_prefix_caching=False,
                                                       block_size=64),
              attention_config=NS(hisparse_config={}))


class GlmLayerTest(unittest.TestCase):
    def test_pack_regular_groups_without_inflating_the_slab_or_splitting_a_selector(self):
        main = [(i, str(i), NS(page_size_bytes=73728)) for i in range(10)]
        independent = list(placement.resident_groups(main, list(range(10)), {0,2,8}, 84480))
        self.assertEqual([list(g) for g in independent], [[str(i)] for i in (1,3,4,5,6,7,9)])
        shared = list(placement.resident_groups(main, [0,1,2,2,2,2,6,6,6,6], {4,5,9}, 84480))
        self.assertEqual([list(g) for g in shared], [["0"],["1"],["2","3"],["6","7","8"]])

    def test_owner_topology_survives_resident_owners_and_shuffled_specs(self):
        types = ["full", "full", "full"] + ["shared"] * 3 + ["full"] + ["shared"] * 3
        cfg = config(types)
        plan = placement.Placement("glm53", len(types), frozenset([4, 5, 9]))
        names = {f"model.layers.{i}.self_attn.attn": NS(copy_with_new_block_size=lambda bs: bs)
                 for i in (9, 4, 5)}
        with patch.object(placement, "policy", return_value=plan):
            units = placement.hot_units(cfg, names, 64)
        self.assertEqual([[plan.layer_id(name) for name, spec in u] for u in units], [[4, 5], [9]])

    def test_physical_registration_follows_logical_owner_across_both_domains(self):
        class Builder:
            def __init__(self, logical, capacity):
                self.logical_topk_indices = logical
                self.max_decode_rows = capacity
                self.current_group = NS(count=0, cache=lambda i: NS(runtime=NS(device=0)))

            def register_layer(self, actual, cfg, **kwargs):
                group = self.current_group
                group.count += 1
                return group, group.count - 1
        cfg = config(["full", "shared", "shared", "shared", "full", "shared"])
        plan = placement.Placement("glm53", 6, frozenset([2, 3, 4]))
        root = Builder(object(), 4)
        fake = NS(SparseMLAIndexGroupBuilder=Builder)
        torch = NS(cuda=NS(Stream=lambda device: ("stream", device), Event=object))
        with patch.dict("sys.modules", {"vllm.v1.attention.backends.mla.index_group": fake, "torch": torch}), \
             patch.dict(os.environ, {"VLLM_GLM_SIDESTREAM": "2"}), \
             patch.object(placement, "policy", return_value=plan):
            registered = [route.LayerRegistration(root, f"model.layers.{i}.self_attn.attn").register_layer(
                i in (0, 4), cfg) for i in range(6)]
        self.assertIs(registered[0][0], registered[1][0])
        self.assertIs(registered[0][0]._glm_hot_followers, registered[2][0])
        self.assertIs(registered[2][0], registered[3][0])
        self.assertIsNot(registered[2][0], registered[4][0])
        self.assertIsNot(registered[4][0], registered[5][0])
        self.assertEqual([idx for group, idx in registered], [0, 1, 0, 1, 0, 0])
        prefetch = registered[2][0]._glm_prefetch
        self.assertEqual((prefetch.stream, prefetch.side_resolve, len(prefetch.layer_ready)),
                         (root._glm_decode_stream, True, 2))
        self.assertFalse(hasattr(registered[4][0], "_glm_prefetch"))
        self.assertTrue(all(b.logical_topk_indices is root.logical_topk_indices
                            for b in root._glm_layer_groups.values()))

    def test_stage_once_at_owner_and_consume_real_shared_result(self):
        events = []
        logical = np.array([[4, 8]])
        physical = np.array([[75, 23]])
        state = NS(physical_topk_indices=physical, valid_topk_counts=np.array([2]))
        first = NS(runtime=NS(index_group=NS(shared_topk=state)))
        second = NS(runtime=NS(_swap_staged=False, _stage_this_layer=lambda rows: events.append("gather2")))
        hot = NS(caches=[first, second], cache=lambda i: first, _glm_resident_owner=True,
                 request_ids=np.array([0]), prepare_for_batch=lambda i, m: events.append("prepare"))
        def resolve(i, topk, metadata, **kw):
            np.testing.assert_array_equal(topk, logical)
            events.append("resolve+gather1")
        hot.convert_logical_to_physical_topk = resolve
        owner = NS(_glm_hot_followers=hot)
        meta = NS(num_decode_tokens=1, num_actual_tokens=1, decode_max_query_len=1)
        with self.assertRaises(RuntimeError):
            route.early_result(hot, 0, logical, meta, True)
        route.stage_at_resident_owner(owner, 0, logical, meta)
        self.assertEqual(events, ["prepare", "resolve+gather1", "gather2"])
        result, counts = route.early_result(hot, 0, logical, meta, True)
        self.assertTrue(np.shares_memory(result, physical))
        np.testing.assert_array_equal(counts, [2])
        with self.assertRaises(RuntimeError):
            route.early_result(hot, 0, logical, meta, True)
        meta.num_actual_tokens = 6
        route.stage_at_resident_owner(owner, 0, logical, meta)
        self.assertIsNone(route.early_result(hot, 0, logical, meta, True))
        self.assertEqual(len(events), 3)

    def test_exact_linux_sources_compose(self):
        default = Path(__file__).resolve().parents[1] / "inspection/glm-takeover-source-20261202"
        for name in overlay.PINS:
            if "VLLM_GLM_TEST_INSTALLED" in os.environ:
                import importlib.util
                path = Path(importlib.util.find_spec(name).origin)
            else:
                path = default.joinpath(*name.split(".")).with_suffix(".py")
                if name == overlay.FLASH:
                    path = default.joinpath("agy-overlay", *name.split(".")[1:]).with_suffix(".py")
                if not path.exists():
                    self.skipTest("pinned source tree unavailable")
            src = path.read_bytes().replace(b"\r\n", b"\n")
            self.assertIn("_glm_host_backed" if name == overlay.COMMON else "vllm_glm_layer",
                          overlay.patch_source(name, src))
            with self.assertRaises(ValueError):
                overlay.patch_source(name, src + b"\n")

    def test_side_mode_rejects_unknown_values(self):
        for value, mode in ((None, 0), ("0", 0), ("1", 1), ("2", 2)):
            with patch.dict(os.environ, {} if value is None else {"VLLM_GLM_SIDESTREAM": value}, clear=True):
                self.assertEqual(route.side_mode(), mode)
        for value in ("", "3", "true"):
            with patch.dict(os.environ, {"VLLM_GLM_SIDESTREAM": value}), self.assertRaises(ValueError):
                route.side_mode()

    def test_side_resolve_runs_on_the_side_stream_after_the_owner_topk(self):
        self.test_side_gather_joins_only_at_each_consumer(side_resolve=True)

    def test_side_gather_joins_only_at_each_consumer(self, side_resolve=False):
        events = []

        def stream(name):
            return NS(name=name, wait_event=lambda event: events.append((name, "wait", event.id)))

        def event():
            event_ids.append(len(event_ids))
            ordinal = event_ids[-1]
            return NS(id=ordinal, record=lambda stream: events.append((stream.name, "record", ordinal)))

        event_ids = []
        compute = stream("compute")
        side = stream("side")
        current = [compute]

        @contextmanager
        def use(stream):
            current.append(stream)
            yield
            current.pop()

        cuda = NS(Event=event, current_stream=lambda device: current[-1], stream=use)
        prefetch = route.FollowerPrefetch(cuda, side, side_resolve)
        prefetch.register_consumer()
        prefetch.register_consumer()
        indices = np.arange(12).reshape(6, 2)
        counts = np.arange(6)
        shared = NS(physical_topk_indices=indices, valid_topk_counts=counts)
        selected_rows = slice(2, 4)
        first = NS(runtime=NS(device=0, hot=NS(block_size=64), index_group=NS(shared_topk=shared),
                              _step_rows=lambda n: selected_rows,
                              _resolve_residency=lambda **kw: events.append(
                                  ("resolve", current[-1].name, kw["shared_rows"])),
                              _swap_rows=lambda rows: events.append(("gather0", rows))),
                   source_block_table=object())
        second = NS(runtime=NS(_swap_rows=lambda rows: events.append(("gather1", rows))))
        group = NS(caches=[first, second], cache=lambda idx: first, request_ids=np.array([0, 1]))
        topk = indices[:2]
        metadata = NS(block_size=64)
        prefetch.submit(group, topk, metadata)
        ready = [("compute", "record", 0), ("side", "wait", 0)]
        self.assertEqual(events, (ready + [("resolve", "side", selected_rows)] if side_resolve
                                  else [("resolve", "compute", selected_rows)] + ready) + [
            ("gather0", selected_rows), ("side", "record", 1),
            ("gather1", selected_rows), ("side", "record", 2),
        ])
        with self.assertRaises(RuntimeError):
            prefetch.submit(group, topk, metadata)
        with self.assertRaises(RuntimeError):
            prefetch.consume(1, 0, 2, True)
        actual_indices, actual_counts = prefetch.consume(0, 0, 2, True)
        np.testing.assert_array_equal(actual_indices, indices[selected_rows])
        np.testing.assert_array_equal(actual_counts, counts[selected_rows])
        np.testing.assert_array_equal(prefetch.consume(1, 0, 2, False), indices[selected_rows])
        self.assertEqual(events[-2:], [("compute", "wait", 1), ("compute", "wait", 2)])
        with self.assertRaises(RuntimeError):
            prefetch.consume(0, 0, 2, True)
        prefetch.submit(group, topk, metadata)

    def test_independent_glm51_and_invalid_mask(self):
        cfg = config(["full", "full", "full"])
        cfg.model_config.hf_text_config.indexer_types = None
        p = placement.Placement.parse(dict(version=1, family="glm51", layer_count=3, offload_layers=[0]))
        self.assertEqual(p.owners(cfg), (0, 1, 2))
        for ids in ([0, 0], [], [True], [3]):
            with self.assertRaises(ValueError):
                placement.Placement.parse(dict(version=1, family="glm53", layer_count=3, offload_layers=ids))


if __name__ == "__main__":
    unittest.main()
