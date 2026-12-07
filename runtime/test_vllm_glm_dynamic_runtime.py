from collections import namedtuple
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from benchmarks import vllm_verified_resident_backing as backing
from runtime import vllm_glm_dynamic_engine as engine
from runtime import vllm_glm_dynamic_graph as graph
from runtime import vllm_glm_dynamic_manifest as dm
from runtime import vllm_glm_dynamic_overlay as overlay
from runtime import vllm_glm_dynamic_route as route
from runtime import vllm_glm_dynamic_transfer as transfer
from runtime.test_vllm_glm_dynamic_manifest import checkpoint

MANIFEST = dm.parse(dm.canonical(dm.build(checkpoint())))
Mode = namedtuple("Mode", "name")
Desc = namedtuple("Desc", "num_tokens")
S12 = MANIFEST.offloaded(1)


class FakeCuda:
    def __init__(self):
        self.events = []
        self.capturing = False
        self.compute = self.Stream("compute")

    def Stream(self, name="side", device=None):
        log = self.events
        return NS(name=name, wait_event=lambda event: log.append((name, "wait", event.id)))

    def Event(self):
        log, ordinal = self.events, sum(1 for e in self.events if e[0] == "new") + 1
        log.append(("new", ordinal))
        return NS(id=ordinal, record=lambda stream: log.append((stream.name, "record", ordinal)))

    def current_stream(self, device=None):
        return self.compute

    def stream(self, stream):
        return nullcontext()

    def is_current_stream_capturing(self):
        return self.capturing


def engine_config(**changes):
    hf = NS(**checkpoint())
    cfg = NS(model_config=NS(hf_text_config=hf, dtype="torch.bfloat16"),
             parallel_config=NS(tensor_parallel_size=8, world_size=8, pipeline_parallel_size=1,
                                decode_context_parallel_size=1, prefill_context_parallel_size=1),
             speculative_config=None, cache_config=NS(cache_dtype="bfloat16", enable_prefix_caching=False,
                                                      block_size=64),
             attention_config=NS(hisparse_config=NS(device_buffer_size=4096)))
    for key, value in changes.items():
        setattr(cfg, key, value)
    return cfg


class Group:
    """Native HiSparse index group surface used by the routes."""

    def __init__(self, layer, events, rows=4):
        self.layer = layer
        self.request_ids = np.arange(rows)
        self.physical_topk_indices = np.zeros((rows, 2), dtype=np.int64)
        self.valid_topk_counts = np.zeros(rows, dtype=np.int64)
        shared = NS(physical_topk_indices=np.full((rows, 2), 1000 + layer), valid_topk_counts=np.full(rows, 2))
        runtime = NS(device=0, hot=NS(block_size=64), index_group=NS(shared_topk=shared),
                     _step_rows=lambda n: slice(0, n),
                     _resolve_residency=lambda **kw: events.append(("resolve", layer, kw["topk_indices"].shape)),
                     _swap_rows=lambda rows: events.append(("gather", layer)), reset_hot_state=lambda: None)
        self._cache = NS(runtime=runtime, source_block_table=f"source-{layer}", block_table=f"resident-{layer}",
                         view=NS(attention_block_stride=64))
        self.prepared = 0

    def cache(self, index):
        return self._cache

    def prepare_for_batch(self, index, metadata):
        self.prepared += 1


@contextmanager
def registered(cuda):
    events = []

    class Builder:
        def __init__(self, logical, rows):
            self.logical, self.rows = logical, rows

        def register_layer(self, producer, cfg, **kwargs):
            assert self._glm_offloaded is True
            return Group(len(created), events), 0

    created = []
    backbone = NS(logical_topk_indices=object(), max_decode_rows=4)
    fake = NS(SparseMLAIndexGroupBuilder=Builder)
    with patch.dict("sys.modules", {"vllm.v1.attention.backends.mla.index_group": fake}), \
            patch.object(dm, "load_manifest", return_value=MANIFEST), patch.object(route, "_cuda", return_value=cuda):
        cfg = engine_config()
        for layer in range(78):
            group, index = route.LayerRegistration(backbone, f"model.layers.{layer}.self_attn.attn").register_layer(
                MANIFEST.topology.owners[layer] == layer, cfg)
            created.append(group)
        yield backbone._glm_dynamic_registry, created, events


def decode(tokens=2):
    return NS(num_decode_tokens=tokens, num_actual_tokens=tokens, decode_max_query_len=1, block_size=64)


class RouteTest(unittest.TestCase):
    def setUp(self):
        token = graph.ROUTE.set(None)
        self.addCleanup(graph.ROUTE.reset, token)

    def test_every_layer_owns_a_host_backed_group_and_followers_share_their_owner(self):
        cuda = FakeCuda()
        with registered(cuda) as (registry, groups, _):
            self.assertEqual(len(registry.groups), 78)
            self.assertEqual([layer for layer, _ in registry.followers(74)], [75, 76, 77])
            self.assertEqual(sorted(registry.prefetch), [o for o in MANIFEST.topology.leaders if o > 1])
            self.assertIs(groups[77]._glm_dynamic_registry, registry)
            with self.assertRaises(ValueError):
                route.LayerRegistration(NS(_glm_dynamic_registry=registry, logical_topk_indices=None,
                                           max_decode_rows=4), "model.layers.3.self_attn.attn").register_layer(True, None)

    def test_engine_settings_and_checkpoint_owners_are_checked(self):
        for change in (dict(speculative_config=object()),
                       dict(attention_config=NS(hisparse_config=NS(device_buffer_size=2048))),
                       dict(cache_config=NS(cache_dtype="fp8", enable_prefix_caching=False, block_size=64))):
            with self.assertRaises(ValueError):
                route.check_engine(engine_config(**change), MANIFEST)
        cfg = engine_config()
        cfg.model_config.hf_text_config.index_skip_topk_offset = 2
        with self.assertRaises(ValueError):
            route.Registry(NS(), cfg, MANIFEST)

    def test_tier_routes_direct_reads_prefetched_followers_and_native_owners(self):
        cuda = FakeCuda()
        calls = []
        convert = lambda req, table, topk, **kw: calls.append((table, kw["BLOCK_STRIDE_ROWS"]))
        with registered(cuda) as (registry, groups, events):
            graph.set_route(1, 3, MANIFEST)
            topk = np.zeros((2, 2048))
            route.stage_at_resident_owner(groups[74], 0, topk, decode())
            self.assertEqual(groups[77].prepared, 1)
            self.assertEqual(events, [("resolve", 77, (2, 2048)), ("gather", 77)])
            utils = NS(triton_convert_req_index_to_global_index=convert)
            with patch.dict("sys.modules", {"vllm.v1.attention.backends.mla.sparse_utils": utils}):
                out, counts = route.early_result(groups[76], 0, topk, decode(), True)
                self.assertEqual(calls, [("resident-76", 64)])
                self.assertTrue(np.shares_memory(out, groups[76].physical_topk_indices))
                physical, _ = route.early_result(groups[77], 0, topk, decode(), True)
                np.testing.assert_array_equal(physical, np.full((2, 2), 1077))
                self.assertIn(("compute", "wait", registry.prefetch[74].ready[77].id), cuda.events)
                self.assertIsNone(registry.prefetch[74].plan)
            graph.set_route(6, 4, MANIFEST)
            self.assertIn(57, S12 | MANIFEST.offloaded(6))
            self.assertIsNone(route.early_result(groups[MANIFEST.layer_order[57]], 0, topk, decode(), True))
            self.assertEqual(graph.CAPTURE_TALLY[76], "direct")
            self.assertEqual(graph.CAPTURE_TALLY[77], "prefetched")
            self.assertEqual(graph.CAPTURE_TALLY[MANIFEST.layer_order[57]], "native")

    def test_plans_are_consumed_once_inside_one_capture_segment(self):
        cuda = FakeCuda()
        with registered(cuda) as (registry, groups, _):
            graph.set_route(1, 1, MANIFEST)
            topk = np.zeros((2, 8))
            route.stage_at_resident_owner(groups[74], 0, topk, decode())
            with self.assertRaises(RuntimeError):
                route.stage_at_resident_owner(groups[74], 0, topk, decode())
            cuda.capturing = True
            with self.assertRaises(RuntimeError):
                route.early_result(groups[77], 0, topk, decode(), True)
            cuda.capturing = False
            with self.assertRaises(RuntimeError):
                registry.prefetch[74].consume(77, groups[77], 3, True)
            route.early_result(groups[77], 0, topk, decode(), False)
            with self.assertRaises(RuntimeError):
                registry.prefetch[74].consume(77, groups[77], 2, True)

    def test_no_route_or_mixed_batches_fall_back_to_native_paths(self):
        cuda = FakeCuda()
        with registered(cuda) as (_, groups, events):
            topk = np.zeros((2, 8))
            route.stage_at_resident_owner(groups[74], 0, topk, decode())
            self.assertIsNone(route.early_result(groups[77], 0, topk, decode(), True))
            graph.set_route(1, 1, MANIFEST)
            mixed = NS(num_decode_tokens=2, num_actual_tokens=9, decode_max_query_len=1, block_size=64)
            route.stage_at_resident_owner(groups[74], 0, topk, mixed)
            self.assertEqual(events, [])
            self.assertIsNone(route.early_result(groups[77], 0, topk, mixed, True))
            self.assertIsNone(route.early_result(groups[77], 0, topk, NS(decode_max_query_len=2), True))


class FakeManager:
    use_breakable_cg = False

    def __init__(self, modes=("FULL",), samples=None):
        self._capture_descs = {Mode(m): None for m in modes}
        self._capture_mem_samples = samples
        self.graphs, self.pool = {}, "global"


def fake_graph_module(buckets=(1, 2, 4, 9)):
    replays = []

    class Manager(FakeManager):
        def capture(self, *args, **kwargs):
            tier = graph.ROUTE.get()[0]
            for layer in range(78):
                graph.note(layer, "native" if graph.offloaded(layer) else "direct")
            for bucket in buckets:
                self.graphs[Desc(bucket)] = (tier, bucket)
            if self._capture_mem_samples is not None:
                self._capture_mem_samples.extend([10, 2])

        def run_fullgraph(self, desc):
            replays.append(self.graphs[desc])
            return self.graphs[desc]

        def dispatch(self, num_reqs, num_tokens, uniform_token_count, *args):
            return NS(cg_mode=NS(name="NONE"), num_tokens=num_tokens)

    module = NS(ModelCudaGraphManager=Manager, torch=NS(cuda=NS(graph_pool_handle=lambda: object())),
                profile_cudagraph_memory=lambda runner: runner(), _extrapolate_full_graph_memory=lambda s, t: sum(s))
    return module, replays


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {dm.RECEIPTS_ENV: self.tmp.name})
        self.env.start()
        token = graph.ROUTE.set(None)
        self.addCleanup(graph.ROUTE.reset, token)
        self.addCleanup(self.env.stop)
        self.addCleanup(self.tmp.cleanup)
        graph.BINDING.update(live=None, generation=0)

    def receipts(self):
        path = Path(self.tmp.name) / "worker-rank-0.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_each_tier_is_captured_and_replayed_with_its_own_route(self):
        module, replays = fake_graph_module()
        graph.install_manager(module, MANIFEST)
        manager = module.ModelCudaGraphManager()
        with self.assertRaises(ValueError):
            manager.capture()
        graph.bind((11, 22))
        manager.capture()
        self.assertEqual(len(manager._glm_graphs_by_tier), 10)
        capture = self.receipts()[0]
        self.assertEqual(capture["buckets"], [1, 2, 4, 9])
        self.assertEqual(capture["routes"]["0"], {"direct": 78})
        self.assertEqual(capture["routes"]["6"], {"direct": 78 - 63, "native": 63})
        desc = next(d for d in manager._glm_graphs_by_tier[0] if d.num_tokens == 9)
        for tier, epoch in ((0, 0), (1, 1), (1, 1), (5, 2)):
            graph.set_route(tier, epoch, MANIFEST)
            tier_desc = next(d for d in manager._glm_graphs_by_tier[tier] if d.num_tokens == 9)
            self.assertEqual(manager.run_fullgraph(tier_desc), (tier, 9))
        self.assertEqual(replays, [(0, 9), (1, 9), (1, 9), (5, 9)])
        epochs = [r for r in self.receipts() if r["event"] == "glm_dynamic_graph_replays"]
        self.assertEqual([(r["epoch"], r["tier"], r["replays"]) for r in epochs],
                         [(0, 0, {"9": 1}), (1, 1, {"9": 2})])
        self.assertEqual(manager.run_fullgraph(desc), (5, 9))
        with self.assertRaises(ValueError):
            manager.run_fullgraph(Desc(3))
        graph.bind((33, 44))
        graph.set_route(5, 3, MANIFEST)
        with self.assertRaises(ValueError):
            manager.run_fullgraph(next(d for d in manager._glm_graphs_by_tier[5] if d.num_tokens == 9))
        with self.assertRaises(ValueError):
            manager.capture()

    def test_breakable_and_piecewise_graphs_are_refused(self):
        module, _ = fake_graph_module()
        graph.install_manager(module, MANIFEST)
        graph.bind((1, 2))
        breakable = module.ModelCudaGraphManager()
        breakable.use_breakable_cg = True
        with self.assertRaises(ValueError):
            breakable.capture()
        with self.assertRaises(ValueError):
            module.ModelCudaGraphManager(modes=("FULL", "PIECEWISE")).capture()

    def test_profiling_estimates_every_tier_and_misses_are_reported(self):
        module, _ = fake_graph_module()
        graph.install_manager(module, MANIFEST)
        samples = []
        manager = module.ModelCudaGraphManager(samples=samples)

        def runner():
            manager.capture()
            return module._extrapolate_full_graph_memory(samples, 4)

        self.assertEqual(module.profile_cudagraph_memory(runner), 120)
        graph.bind((1, 2))
        live = module.ModelCudaGraphManager()
        live.capture()
        graph.set_route(2, 5, MANIFEST)
        live.dispatch(7, 7, 1, 0)
        live.dispatch(7, 7, 1, 0)
        misses = [r for r in self.receipts() if r["event"] == "glm_dynamic_graph_miss"]
        self.assertEqual([(m["epoch"], m["tier"], m["num_tokens"]) for m in misses], [(5, 2, 7)])


def votes_for(rank, *rounds):
    rounds = iter(rounds)
    return lambda vote: [vote if i == rank else row for i, row in enumerate(next(rounds))]


class TransferTest(unittest.TestCase):
    def worker(self):
        rows = 64
        resident = np.zeros((10, rows, 576), dtype=np.uint16)
        host = np.zeros((10, rows * 576), dtype=np.uint16)

        class Arr:
            def __init__(self, a):
                self.a = a
                self.ndim, self.shape = a.ndim, a.shape

            def stride(self, d):
                return self.a.strides[d] // self.a.itemsize

            def element_size(self):
                return self.a.itemsize

        name = "model.layers.5.self_attn.attn"
        group = NS(layer_names=[name + ".hisparse_resident"], kv_cache_spec=NS())
        return NS(cache_layer_names=[name], host_caches=[Arr(host)], resident_caches=[Arr(resident)],
                  kv_cache_config=NS(kv_cache_groups=[group]), kernel_block_size=rows, pages_per_host_block=1)

    def restore(self, rank, *rounds, copy=lambda *a: None):
        commands = (transfer.RestorePage(7, "r", 3, 2, 0, 0, 4),)
        return transfer._restore(self.worker(), commands, rank=rank, world_size=8, synchronize=lambda: None,
                                 gather=votes_for(rank, *rounds), host_geometry=lambda host, row: (64, row),
                                 resident_spec=NS, copy_page=copy)

    def test_all_ranks_copy_or_all_ranks_report_the_same_failure(self):
        ok_votes = [(i, (7,), None) for i in range(8)]
        copied = [(i, 64 * 576 * 2, None) for i in range(8)]
        self.assertEqual(self.restore(0, ok_votes, copied), (True, (7,), dict(stage="copy", bytes=73728, pages=1)))
        late = list(copied)
        late[6] = (6, 64 * 576 * 2, "RuntimeError: rank 6 copy fault")
        self.assertEqual(self.restore(0, ok_votes, late)[2]["failures"], [late[6]])
        bad = list(ok_votes)
        bad[5] = (5, (7,), "RuntimeError: rank 5 failed")
        ok, ids, detail = self.restore(0, bad)
        self.assertEqual((ok, ids, detail["stage"]), (False, (7,), "preflight"))
        self.assertEqual(detail["failures"], [bad[5]])

        def broken(*args):
            raise RuntimeError("copy fault")
        votes = iter([ok_votes, [(i, 0, None) for i in range(8)]])
        result = transfer._restore(self.worker(), (transfer.RestorePage(7, "r", 3, 2, 0, 0, 4),), rank=3,
                                   world_size=8, synchronize=lambda: None,
                                   gather=lambda vote: [vote if i == 3 else row for i, row in
                                                        enumerate(next(votes))],
                                   host_geometry=lambda host, row: (64, row), resident_spec=NS, copy_page=broken)
        self.assertEqual((result[0], result[2]["stage"]), (False, "copy"))
        skew = list(ok_votes)
        skew[2] = (2, (8,), None)
        with self.assertRaises(RuntimeError):
            self.restore(0, skew)

    def test_failure_markers_round_trip(self):
        self.assertEqual(transfer.restore_failure_id(transfer.restore_failure_marker(41)), 41)
        self.assertIsNone(transfer.restore_failure_id(41))

    def test_route_acceptance_votes_and_resets_changed_layers(self):
        resets = []
        names = [f"model.layers.{i}.self_attn.attn" for i in range(78)]
        handles = [NS(runtime=NS(reset_hot_state=lambda i=i: resets.append(i))) for i in range(78)]
        state, routes = {}, []
        accept = lambda command, vote=lambda v: [v] * 8: transfer.accept_route(
            state, command, handles=handles, names=names, vote=vote,
            set_route=lambda tier, epoch: routes.append((tier, epoch)), manifest=MANIFEST)
        command = lambda tier, epoch: NS(route_layers=tuple(sorted(MANIFEST.offloaded(tier))), epoch=epoch, tier=tier)
        self.assertEqual(accept(command(0, 0)), [])
        self.assertEqual(accept(command(1, 1)), sorted(S12))
        self.assertEqual(sorted(resets), sorted(S12))
        resets.clear()
        self.assertEqual(accept(command(1, 1)), [])
        accept(command(2, 3))
        self.assertEqual(sorted(resets), sorted(MANIFEST.offloaded(2)))
        self.assertEqual(routes[-1], (2, 3))
        with self.assertRaises(ValueError):
            accept(command(1, 2))
        with self.assertRaises(ValueError):
            accept(NS(route_layers=(1, 2), epoch=9, tier=1))
        with self.assertRaises(RuntimeError):
            accept(command(3, 9), vote=lambda v: [v] * 7 + [(9, ())])

    def test_worker_hooks_publish_restore_acks_or_failure_markers(self):
        class Worker:
            def __init__(self):
                self.cache_handles, self.cache_layer_names = [], []

            def start_step(self, metadata):
                self.started = True

            def take_transfer_updates(self):
                return [1], [1]

            def finish_step(self):
                return NS(cache_hits=5, cache_misses=2, host_to_device_bytes=4096)

        with patch.object(dm, "load_manifest", return_value=MANIFEST):
            transfer.install_worker(NS(HiSparseConnectorWorker=Worker), MANIFEST)
        worker = Worker()
        worker.accept_dynamic_route = lambda command: None
        command = NS(restore_pages=(transfer.RestorePage(4, "r", 1, 2, 0, 0, 3),))
        for ok, expected in ((True, ([1, 4], [1, 4])), (False, ([1], [1, transfer.restore_failure_marker(4)]))):
            with patch.object(transfer, "restore_pages", return_value=(ok, (4,))):
                worker.start_step(NS(command=command))
            self.assertEqual(worker.take_transfer_updates(), expected)
        worker.finish_step()
        worker.finish_step()
        self.assertEqual(worker._glm_dynamic_swap, dict(hits=10, misses=4, h2d_bytes=8192))


class EngineAndOverlayTest(unittest.TestCase):
    def test_engine_barrier_drains_before_transition(self):
        calls = []
        control = NS(set_inflight_batches=lambda n: calls.append(("depth", n)),
                     process_transition_at_barrier=lambda: calls.append("barrier"), needs_drain=True,
                     _receipt=lambda event, **fields: calls.append(event))
        eng = NS(scheduler=NS(kv_cache_manager=NS(hisparse_coordinator=control)),
                 vllm_config=NS(scheduler_config=NS(async_scheduling=True, max_num_seqs=9),
                                compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY"),
                                                      cudagraph_capture_sizes=[1, 2, 4, 8, 9])),
                 batch_queue_size=2)
        self.assertFalse(engine.enter_step(eng, 1))
        self.assertTrue(engine.enter_step(eng, 0))
        self.assertEqual(calls, ["engine_runtime", ("depth", 1), ("depth", 0), "barrier"])
        self.assertEqual(engine.runtime_receipt(eng)["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_engine_patch_applies_to_the_pinned_core(self):
        root = os.environ.get("VLLM_SRC")
        path = Path(root or "/nonexistent") / "vllm/v1/engine/core.py"
        if not path.exists():
            self.skipTest("set VLLM_SRC to the pinned vLLM tree")
        patched = engine.patch_source(path.read_bytes()).decode()
        self.assertEqual(patched.count("schedule_at_boundary(self,"), 2)
        self.assertEqual(patched.count("before_output(self,"), 2)
        compile(patched, "core.py", "exec")
        with self.assertRaises(ValueError):
            engine.patch_source(path.read_bytes() + b"\n")

    def test_launch_environment_must_match_the_backing_switches(self):
        good = {key: "1" for key in overlay.BACKING_ENV}
        overlay.check_launch_environment(MANIFEST, good)
        for env in ({}, dict(good, VLLM_GLM_LAYER_CONFIG="x"), dict(good, VLLM_GLM_SIDESTREAM="1"),
                    {overlay.BACKING_ENV[1]: "1"}):
            with self.assertRaises(ValueError):
                overlay.check_launch_environment(MANIFEST, env)

    def test_install_requires_the_pinned_manifest_and_writes_a_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            dm.write_new(path, MANIFEST.data)
            env = {dm.ENV: str(path), dm.SHA_ENV: dm.sha256(path.read_bytes()).hexdigest(),
                   dm.RECEIPTS_ENV: tmp, **{key: "1" for key in overlay.BACKING_ENV}}
            dm.load_manifest.cache_clear()
            meta = []
            with patch.dict(os.environ, env), patch.object(overlay.sys, "meta_path", meta), \
                    patch.dict(overlay.sys.modules, {}, clear=False):
                for name in overlay.MODULES:
                    overlay.sys.modules.pop(name, None)
                record = overlay.install()
            dm.load_manifest.cache_clear()
            self.assertTrue(isinstance(meta[0], overlay.Finder))
            self.assertEqual(record["manifest_digest"], MANIFEST.digest)
            self.assertTrue(list(Path(tmp).glob("install-*.jsonl")))

    def test_after_import_wires_every_hook(self):
        from runtime import vllm_glm_dynamic_coordinator as coordinator

        class Scheduler:
            def __init__(self, waiting):
                self.waiting = waiting
                self.observed = []
                self.kv_cache_manager = NS(hisparse_coordinator=NS(
                    observe_pressure=lambda required_blocks: self.observed.append(required_blocks)))

            def schedule(self):
                return "native"

        scheduler_module = NS(Scheduler=Scheduler)
        overlay.after_import(overlay.SCHEDULER, scheduler_module, MANIFEST, None)
        idle, busy = Scheduler([]), Scheduler(["r"])
        self.assertEqual((idle.schedule(), idle.observed, busy.schedule(), busy.observed),
                         ("native", [0], "native", []))
        native = NS(HiSparseCoordinator=type("Native", (), {}))
        overlay.after_import(overlay.COORDINATOR, native, MANIFEST, None)
        self.assertTrue(native.HiSparseCoordinator.supports_staged_restore)
        with patch.object(coordinator, "install_manager_hooks") as hooks:
            overlay.after_import(overlay.MANAGERS, NS(), MANIFEST, None)
        hooks.assert_called_once()
        self.assertTrue(hooks.call_args.kwargs["attest_candidate_scan"])

    def test_attention_sources_use_the_dynamic_route_module(self):
        root = os.environ.get("VLLM_GLM_KIT_SOURCES")
        if not root:
            self.skipTest("set VLLM_GLM_KIT_SOURCES to the pinned kit tree")
        for name in overlay.ATTENTION:
            raw = (Path(root) / Path(*name.split("."))).with_suffix(".py").read_bytes()
            source = overlay.source_for(name, raw).decode()
            self.assertNotIn("vllm_glm_layer_runtime", source)


class BackingTest(unittest.TestCase):
    def test_launch_mode_and_geometry_follow_the_dynamic_key(self):
        self.assertEqual(backing.launch_mode({"VLLM_GLM_DYNAMIC_CONFIG": "m"}), ("dynamic", "VLLM_GLM_DYNAMIC_CONFIG"))
        self.assertEqual(backing.launch_geometry({"VLLM_GLM_DYNAMIC_CONFIG": "m"}),
                         dict(family="glm53", layers=78, page=64))
        self.assertEqual(backing.launch_geometry({"VLLM_DYNAMIC_LAYER_CONFIG": "m"})["page"], 128)
        self.assertIsNone(backing.launch_geometry({}))
        with self.assertRaises(ValueError):
            backing.launch_mode({"VLLM_GLM_DYNAMIC_CONFIG": "a", "VLLM_DYNAMIC_LAYER_CONFIG": "b"})

    def test_host_witness_binds_all_glm_layers_to_the_page_table(self):
        table = [5, 9, 2]
        tokens = 150
        slots = np.asarray(table)[np.arange(tokens) // 64] * 64 + np.arange(tokens) % 64
        hosts = {layer: (None, slots, False) for layer in range(78)}
        witness = backing.host_backing_witness([table], hosts, tokens, layers=78, page=64)
        self.assertEqual(witness, backing.table_witness(table, tokens, layers=78, page=64))
        hosts[3] = (None, slots + 1, False)
        with self.assertRaises(ValueError):
            backing.host_backing_witness([table], hosts, tokens, layers=78, page=64)
        del hosts[3]
        with self.assertRaises(ValueError):
            backing.host_backing_witness([table], hosts, tokens, layers=78, page=64)
        with self.assertRaises(ValueError):
            backing.table_witness([5, 5, 2], tokens, layers=78, page=64)


if __name__ == "__main__":
    unittest.main()
