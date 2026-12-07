from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from runtime import elastic_config as ec, elastic_device as dev, elastic_memory as em


def config(enabled, model="minimax_m3"):
    return ec.parse(dict(schema=ec.SCHEMA, model=model, mode="steady",
                         layers=dict(eviction_order=[[3], [4]]), features=dict(index_vmm=enabled)))


@pytest.fixture
def native_factory():
    memory = ModuleType("minimax_memory")
    hisparse = ModuleType("minimax_hisparse_memory")
    calls = []

    class Base:
        def __init__(self, size, page_size, dtype, layer_num, device, enable_memory_saver,
                     start_layer=None, end_layer=None):
            self.size, self.page_size, self.layer_num = size, page_size, layer_num
            self.dtype = self.store_dtype = dtype
            self.start_layer = start_layer or 0
            self.enable_custom_mem_pool = False

    class MHA(Base):
        kv_cache_layout = "nhd"
        post_capture_active = False

        def __init__(self, size, page_size, dtype, layer_num):
            super().__init__(size, page_size, dtype, layer_num, "cpu", False)
            self._create_buffers_normal()

        def _kv_buffer_shapes(self):
            shape = (self.size + self.page_size, 1, 128)
            return shape, shape

        def _create_buffers_normal(self):
            raise AssertionError("main buffers must use the elastic factory")

    class Main(MHA):
        pass

    class KOnly(Base):
        def __init__(self, size, page_size, dtype, head_num, head_dim, layer_num, device, enable_memory_saver):
            calls.append("stock allocation")
            super().__init__(size, page_size, dtype, layer_num, device, enable_memory_saver)
            self.k_buffer = [torch.zeros(size + page_size, head_num, head_dim, dtype=dtype)
                             for _ in range(layer_num)]

        def _finalize_allocation_log(self, size):
            calls.append(("elastic index layout", size))

        def set_k_buffer(self, layer, loc, value):
            self.k_buffer[layer][loc] = value

        def get_key_buffer(self, layer):
            return self.k_buffer[layer]

    class MiniMax:
        def __init__(self, size=512, page_size=128, dtype=torch.bfloat16, head_num=1, head_dim=128,
                     idx_head_dim=128, dense_layer_ids=(), sparse_layer_ids=(3, 4),
                     disable_value_sparse_layer_ids=(3, 4), device="cpu", enable_memory_saver=False,
                     start_layer=0, end_layer=5, enable_hisparse=True, index_dtype=None,
                     main_pool_cls=MHA, index_k_pool_cls=KOnly, index_kv_pool_cls=MHA,
                     host_to_device_ratio=2):
            self.main_pool = Main(size, page_size, dtype, len(sparse_layer_ids))
            self.index_k_pool = index_k_pool_cls(size * host_to_device_ratio, page_size,
                                                 index_dtype or dtype, 1, idx_head_dim,
                                                 len(sparse_layer_ids), device, enable_memory_saver)
            self.dense_pool = self.index_kv_pool = None

        def get_key_buffer(self, layer):
            raise AssertionError("not needed by the pool constructor")

        get_value_buffer = get_kv_buffer = set_kv_buffer = get_key_buffer

    memory.KVCache, memory.MHATokenToKVPool = Base, MHA
    memory.MHATokenToKOnlyPool, memory.MiniMaxSparseKVPool = KOnly, MiniMax
    hisparse.HiSparseMHAMainPool = Main
    modules = {"sglang.srt.mem_cache.memory_pool": memory,
               "sglang.srt.mem_cache.hisparse_memory_pool": hisparse}
    with patch.object(dev.importlib, "import_module", side_effect=modules.__getitem__):
        yield SimpleNamespace(pool=MiniMax, calls=calls, stock_index=KOnly)


def install(native, enabled):
    state = dict(config=config(enabled), backend=em.CpuBackend(torch), chunk_bytes=1 << 16, patched=[])
    dev._minimax_pool(state, torch)
    return state


def test_native_factory_routes_index_and_charges_one_shared_chunk_pool(native_factory):
    state = install(native_factory, True)
    try:
        pool = native_factory.pool()
        memory = state["memory"]
        assert native_factory.calls == [("elastic index layout", 1024)]
        assert state["index_stock_bytes"] == 2 * (1024 + 128) * 256
        assert state["stock_bytes"] - state["index_stock_bytes"] == 4 * (512 + 128) * 256
        assert state["physical_chunks"] == len(memory.handles) == 19
        assert [spec.name for spec in memory.layout.specs if spec.kind == em.ALWAYS] == ["index_k3", "index_k4"]
        assert memory.layout.chunks_needed(tokens=512, hot_rows=128, offloaded=()) == 18
        assert memory.layout.max_tokens_for(19, hot_rows=128, offloaded=()) == 640
        index = pool.index_k_pool.get_key_buffer(1)
        assert (index.shape, index.stride()) == ((1152, 1, 128), (128, 128, 1))
        assert index.data_ptr() == memory.view("index_k4").data_ptr()
        for offloaded in ((), (3,), (3, 4)):
            memory.resize(tokens=128, hot_rows=128, offloaded=offloaded, keep_stale=False)
            assert memory.layout.ranges(memory.layout.specs[-1], tokens=128,
                                        hot_rows=128, offloaded=offloaded) == [(0, 256 * 256)]
            assert memory.buffers["index_k4"].chunks[0] is not None
    finally:
        dev._restore(state)


def test_logical_growth_compaction_and_shrink_preserve_index_data(native_factory):
    state = install(native_factory, True)
    try:
        pool = native_factory.pool()
        memory = state["memory"]
        index = pool.index_k_pool.get_key_buffer(1)
        pointer = index.data_ptr()
        memory.resize(tokens=512, hot_rows=128, offloaded=())
        pool.index_k_pool.set_k_buffer(1, torch.tensor([129]), torch.full((1, 1, 128), 5, dtype=torch.bfloat16))
        memory.resize(tokens=768, hot_rows=128, offloaded={3}, keep_stale=False)
        assert (index[129] == 5).all()
        pool.index_k_pool.set_k_buffer(1, torch.tensor([700]), torch.full((1, 1, 128), 9, dtype=torch.bfloat16))
        [move] = dev._movers(state, state["config"])
        move(torch.tensor([200]), torch.tensor([700]))
        memory.resize(tokens=512, hot_rows=128, offloaded=(), keep_stale=False)
        assert index.data_ptr() == pointer and (index[129] == 5).all() and (index[200] == 9).all()
        assert memory.buffers["index_k4"].chunks[3] is None
        memory.check()
    finally:
        dev._restore(state)


def test_disabled_uses_stock_index_constructor(native_factory):
    state = install(native_factory, False)
    try:
        pool = native_factory.pool()
        assert type(pool.index_k_pool) is native_factory.stock_index
        assert native_factory.calls == ["stock allocation"]
        assert state["index_stock_bytes"] == 0 and state["physical_chunks"] == 10
    finally:
        dev._restore(state)


@pytest.mark.parametrize("kwargs", [
    {"disable_value_sparse_layer_ids": (3,)}, {"dense_layer_ids": (2,)},
    {"index_dtype": torch.float16}, {"page_size": 64}, {"enable_memory_saver": True},
])
def test_unsupported_index_layout_fails_before_allocating(native_factory, kwargs):
    state = install(native_factory, True)
    try:
        with pytest.raises(ValueError, match="K-only index"):
            native_factory.pool(**kwargs)
        assert "factory" not in state and not native_factory.calls
    finally:
        dev._restore(state)


def test_index_vmm_config_is_opt_in_and_minimax_only():
    assert not config(False).feature("index_vmm")
    with pytest.raises(ValueError, match="index_vmm currently requires minimax_m3"):
        config(True, model="dsa")


@pytest.mark.parametrize(("mode", "backend", "handoff", "allowed"), [
    ("null", "mooncake", None, True),
    ("decode", "fake", "b8-overlap-tp4", True),
    ("decode", "fake", None, False),
    ("decode", "mooncake", "b8-overlap-tp4", False),
])
def test_live_registration_rejected(mode, backend, handoff, allowed):
    ctx = SimpleNamespace(
        get_schedule=lambda: SimpleNamespace(disable_overlap_schedule=True),
        get_exec=lambda: SimpleNamespace(
            overlap=SimpleNamespace(enable_two_batch_overlap=False, enable_single_batch_overlap=False),
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend="full"), prefill=SimpleNamespace(backend="disabled")))),
        get_memory=lambda: SimpleNamespace(disable_radix_cache=True),
        get_disagg=lambda: SimpleNamespace(disaggregation_mode=mode,
                                          disaggregation_transfer_backend=backend, enable_pdmux=False),
        get_spec=lambda: SimpleNamespace(speculative_algorithm=None),
        get_parallel=lambda: SimpleNamespace(pp_size=1),
    )
    with patch.object(dev.importlib, "import_module", return_value=ctx):
        assert not dev._context_errors()
        assert (not dev._context_errors(index_vmm=True, file_handoff=handoff)) == allowed


def test_file_restore_checks_bounds_and_backing_before_original_writes(native_factory):
    state = install(native_factory, True)
    handoff = ModuleType("pinned_file_handoff")
    writes = []

    def restore(root, m, rank, ids, hpool, ipool, hrows, irows):
        writes.append(irows.tolist())
        return 42

    restore.__module__ = handoff.__name__
    handoff.restore = restore
    try:
        native_factory.pool()
        memory = state["memory"]
        state["runtime"] = SimpleNamespace(memory=memory, logical=SimpleNamespace(tokens=lambda: 512))
        with patch.object(dev.importlib, "import_module", return_value=handoff):
            dev._guard_index_file_restore(state)
        args = (None,) * 7
        memory.resize(tokens=128, hot_rows=128, offloaded=())
        with pytest.raises(RuntimeError, match="lack physical backing"):
            handoff.restore(*args, torch.tensor([512]))
        for row in (0, 127, 640, 2048):
            with pytest.raises(ValueError, match="active logical allocation"):
                handoff.restore(*args, torch.tensor([row]))
        assert not writes
        memory.resize(tokens=512, hot_rows=128, offloaded=())
        assert handoff.restore(*args, torch.tensor([128, 639])) == 42
        assert writes == [[128, 639]]
    finally:
        dev._restore(state)
    assert handoff.restore is restore


@pytest.mark.parametrize(("mode", "capacity"), [("steady", 262016), ("smooth", 253824)])
def test_tp4_b24_joint_budget_capacity(mode, capacity):
    layers = tuple(range(60))
    cfg = ec.parse(dict(schema=ec.SCHEMA, model="minimax_m3", mode=mode,
                        layers=dict(eviction_order=[list(layers)]),
                        features=dict(index_vmm=True))).resolve(layers)
    layout, geometry = dev.plan_layout(cfg, eligible=layers, device_tokens=199040, ratio=2,
                                       hot_slots=4096, slots=25, page=128, row_bytes=256, buffers=2)
    assert geometry.chunks == 12233867264 // layout.chunk == 5833
    assert layout.max_tokens_for(geometry.chunks, hot_rows=4096, offloaded=()) == capacity
