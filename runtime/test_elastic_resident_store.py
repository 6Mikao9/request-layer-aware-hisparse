"""Check MiniMax resident fusion wiring without importing SGLang or CUDA."""

from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from runtime import elastic_device as dev, elastic_kv as ekv


@pytest.fixture
def store_rig(monkeypatch):
    layer_id, hot_rows = 3, 5
    config = SimpleNamespace(features={"resident_fused_store": True})
    runtime = SimpleNamespace(
        cfg=config, smooth_route=lambda _: False, layer_mode=lambda _: ekv.RESIDENT
    )
    hot_k, hot_v = (torch.full((hot_rows, 2, 8), -9, dtype=torch.bfloat16) for _ in range(2))
    full_k, full_v = (torch.cat((hot, torch.zeros_like(hot))) for hot in (hot_k, hot_v))
    index_k = torch.zeros((hot_rows, 1, 8), dtype=torch.bfloat16)
    index_v = torch.zeros_like(index_k)
    views = {(layer_id, part): dict(full=full, hot=full[:hot_rows], resident=full[hot_rows:])
             for part, full in (("k", full_k), ("v", full_v))}
    state = dict(config=config, runtime=runtime, views=views, eligible=(layer_id,), patched=[])
    monkeypatch.setattr(dev, "_STATE", state)
    calls = []

    class Main:
        def _create_buffers_normal(self):
            raise AssertionError("this fixture injects already allocated buffers")

    class Pool:
        def __init__(self):
            self.main_pool = SimpleNamespace(head_num=2, head_dim=8, dtype=torch.bfloat16,
                                             store_dtype=torch.bfloat16, kv_cache_layout="nhd")
            self.index_k_pool = object()
            self.index_kv_pool = object()

        def get_key_buffer(self, *args):
            raise AssertionError("expected the resident key view")

        def get_value_buffer(self, *args):
            raise AssertionError("expected the resident value view")

        def get_kv_buffer(self, *args):
            raise AssertionError("expected the resident K/V views")

        def set_kv_buffer(self, *args):
            raise AssertionError("expected one fused store")

        def set_fused_kv_index_buffer(self, *args):
            calls.append(("stock", args))

        def _can_fuse_kv_index_store(self, pool, cache_k, cache_idx_k, unit_scales):
            calls.append(("predicate", pool, unit_scales))
            return unit_scales

        def _wait_for_layer(self, layer):
            calls.append(("wait", layer))

        def get_index_k_buffer(self, layer):
            calls.append(("index-k", layer))
            return index_k

        def get_index_kv_buffer(self, layer):
            calls.append(("index-kv", layer))
            return index_k, index_v

    def fused(k_in, v_in, k_out, v_out, ik_in, ik_out, iv_in, iv_out, loc, *,
              num_kv_heads, head_bytes):
        assert num_kv_heads == 2 and head_bytes == 16
        calls.append(("fused", loc))
        k_out.index_copy_(0, loc, k_in)
        v_out.index_copy_(0, loc, v_in)
        ik_out.index_copy_(0, loc, ik_in)
        if iv_in is None:
            assert iv_out is None
        else:
            iv_out.index_copy_(0, loc, iv_in)

    memory = ModuleType("mock_memory_pool")
    memory.MiniMaxSparseKVPool = Pool
    memory.MHATokenToKVPool = Main
    memory.unwrap_write_loc = lambda obj: (obj.loc, obj.swa_loc, obj.full_loc)
    memory.write_loc_is_physical = lambda obj: getattr(obj, "physical", False)
    hisparse = ModuleType("mock_hisparse_memory_pool")
    hisparse.HiSparseMHAMainPool = Main
    kernels = ModuleType("mock_minimax_store_kv_index")
    kernels.store_kv_index = fused
    modules = {
        "sglang.srt.mem_cache.memory_pool": memory,
        "sglang.srt.mem_cache.hisparse_memory_pool": hisparse,
        "sglang.kernels.ops.kvcache.minimax_store_kv_index": kernels,
    }
    pool = Pool()
    with patch.object(dev.importlib, "import_module", side_effect=modules.__getitem__):
        dev._minimax_pool(state, torch)
        loc = torch.tensor([1, 4])
        wrapped = SimpleNamespace(loc=loc, swa_loc=torch.tensor([0, 0]), full_loc=torch.tensor([2, 2]))
        k = torch.arange(32, dtype=torch.bfloat16).reshape(2, 2, 8) + 1
        ik = torch.arange(16, dtype=torch.bfloat16).reshape(2, 1, 8) + 20
        try:
            yield SimpleNamespace(pool=pool, runtime=runtime, layer=SimpleNamespace(layer_id=layer_id),
                                  views=views, calls=calls, loc=loc, wrapped=wrapped,
                                  main=(k, k + 35), index=(ik, ik + 57), index_dest=(index_k, index_v))
        finally:
            dev._restore(state)


@pytest.mark.parametrize("with_index_v", [False, True])
def test_fused_store_writes_resident_main_and_selected_index_pool(store_rig, with_index_v):
    r = store_rig
    ik, iv = r.index
    r.pool.set_fused_kv_index_buffer(r.layer, r.wrapped, *r.main, ik, iv if with_index_v else None)
    assert ("index-kv" if with_index_v else "index-k", r.layer.layer_id) in r.calls
    assert ("wait", r.layer.layer_id) in r.calls
    assert [call[0] for call in r.calls].count("fused") == 1
    assert not any(call[0] == "stock" for call in r.calls)
    for part, source in zip(("k", "v"), r.main):
        dest = r.views[r.layer.layer_id, part]
        assert (dest["hot"] == -9).all()
        want = torch.zeros_like(dest["resident"])
        want[r.loc] = source
        torch.testing.assert_close(dest["resident"], want, rtol=0, atol=0)
    for dest, source in zip(r.index_dest, (ik, iv if with_index_v else None)):
        want = torch.zeros_like(dest)
        if source is not None:
            want[r.loc] = source
        torch.testing.assert_close(dest, want, rtol=0, atol=0)


@pytest.mark.parametrize("fallback", [
    "generic", "offloaded", "disabled", "scale", "main-v-dtype", "index-v-dtype",
    "physical-location", "hnd", "no-index",
])
def test_fused_store_preserves_stock_fallback(store_rig, fallback):
    r = store_rig
    scales = {}
    k, v = r.main
    ik, iv = r.index
    if fallback == "generic":
        r.runtime.smooth_route = lambda _: True
    elif fallback == "offloaded":
        r.runtime.layer_mode = lambda _: ekv.OFFLOADED
    elif fallback == "disabled":
        r.runtime.cfg.features["resident_fused_store"] = False
    elif fallback == "scale":
        scales["idx_v_scale"] = 2.0
    elif fallback == "main-v-dtype":
        v = v.float()
    elif fallback == "index-v-dtype":
        iv = iv.float()
    elif fallback == "physical-location":
        r.wrapped.physical = True
    elif fallback == "hnd":
        r.pool.main_pool.use_hnd = True
    else:
        r.pool.index_kv_pool = None
    r.pool.set_fused_kv_index_buffer(r.layer, r.wrapped, k, v, ik, iv, **scales)
    dispatches = [name for name, *_ in r.calls if name in ("stock", "fused")]
    assert dispatches == ["stock"]
    for part in ("k", "v"):
        dest = r.views[r.layer.layer_id, part]
        assert (dest["hot"] == -9).all() and not dest["resident"].any()
    assert all(not dest.any() for dest in r.index_dest)
