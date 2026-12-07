from types import SimpleNamespace

import pytest
import torch

from benchmarks.minimax_arrival_cache import ArrivalCache
from benchmarks.minimax_arrival_manifest import SCHEMA
from benchmarks.minimax_native_tp8_capsule import compact, digest


def sealed(root, rows=3, head_dim=2):
    ids = {"s0": [3 + 8 * i for i in range(rows)], "s1": [4 + 9 * i for i in range(rows)]}
    sources, requests = [], {}
    for source_i, (rid, prompt) in enumerate(ids.items()):
        chunks = []
        selector = digest(rid.encode())
        sources.append(dict(source_rid=rid, input_sha=digest(compact(prompt)),
                            selector_manifest_sha256=selector, prompt_tokens=rows))
        for start in range(0, rows, 2):
            count = min(2, rows - start)
            chunk = root / digest(rid.encode()) / "3" / str(start)
            chunk.mkdir(parents=True)
            files = []
            for layer in range(2):
                values = torch.arange(3 * rows * head_dim).view(3, rows, 1, head_dim) + 30 * source_i + layer
                raw = values[:, start:start + count].contiguous().to(torch.bfloat16)
                payload = raw.view(torch.uint8).numpy().tobytes()
                (chunk / str(layer)).write_bytes(payload)
                files.append(digest(payload))
            raw = compact(dict(rank=3, rid=rid, prefix=start, count=count, dtype="torch.bfloat16",
                               input_sha=digest(compact(prompt[start:start + count])), files=files))
            (chunk / "receipt").write_bytes(raw)
            chunks.append([start, count, digest(raw)])
        requests[rid] = dict(input_sha=digest(compact(prompt)), selector_manifest=selector,
                             first=17, boundary_logprob=-0.25, ranks=[chunks] * 8)
    manifest = compact(dict(schema="minimax-native-tp8-v1", identity="wave", requests=requests))
    (root / "manifest.json").write_bytes(manifest)
    plan = dict(schema=SCHEMA, tp_size=8, capsule_sha256=digest(manifest), wave_identity="wave",
                sources=sources, source_bank_sha256=digest(compact(sources)),
                resources=dict(source_bank_bytes_per_rank=24 * rows * head_dim),
                arrivals=[dict(transport_rid="live0", source_rid="s0")])
    return plan, ids


def load(root, plan, ids, max_bytes=168, *, cpu_contiguous_copy=False):
    return ArrivalCache._load(root, plan, 3, ids, max_bytes=max_bytes, pin_memory=False,
                              layers=2, head_dim=2, bank_size=2,
                              cpu_contiguous_copy=cpu_contiguous_copy)


def test_chunk_merge_and_per_source_nonreadback_qualification(tmp_path):
    plan, ids = sealed(tmp_path)
    cache = load(tmp_path, plan, ids)
    assert cache.payload_bytes == 144
    assert cache.peak_payload_bytes == 168
    k, v, index = cache.get("s1", 1)
    assert k.flatten().tolist() == list(range(31, 37))
    assert v.flatten().tolist() == list(range(37, 43))
    assert index.flatten().tolist() == list(range(43, 49))
    dst = [torch.full((8, 1, 2), -1, dtype=torch.bfloat16) for _ in range(6)]
    main = SimpleNamespace(k_buffer=dst[:2], v_buffer=dst[2:4])
    pool = SimpleNamespace(get_index_k_buffer=dst[4:].__getitem__)
    rows, index_rows = torch.tensor([4, 0, 2]), torch.tensor([1, 5, 7])

    def restore(entry, source="s0", **kwargs):
        return cache.restore(entry, 3, ids[source], main, pool, rows, index_rows, **kwargs)

    live = dict(rid="live0", source_rid="s0", sha=digest(b"s0"))
    with pytest.raises(ValueError, match="qualification"):
        restore(live, readback=False)
    assert restore(live) == (17, -0.25)
    with pytest.raises(ValueError, match="all sources"):
        cache.allow_nonreadback()
    restore(dict(rid="s1", sha=digest(b"s1")), "s1")
    cache.allow_nonreadback()
    assert restore(live, readback=False) == (17, -0.25)
    assert torch.equal(dst[1][rows], cache.get("s0", 1)[0])
    assert torch.equal(dst[5][index_rows], cache.get("s0", 1)[2])
    assert torch.all(dst[1][1] == -1)
    with pytest.raises(ValueError, match="not bound"):
        restore(dict(live, source_rid="s1"))
    with pytest.raises(ValueError, match="selector"):
        restore(live, "s1")
    index_rows[2] = 5
    with pytest.raises(ValueError, match="duplicate"):
        restore(live, readback=False)


def test_peak_limit_payload_hash_and_sealed_identity(tmp_path):
    plan, ids = sealed(tmp_path)
    with pytest.raises(ValueError, match="168 bytes"):
        load(tmp_path, plan, ids, max_bytes=167)
    with pytest.raises(ValueError, match="input"):
        load(tmp_path, plan, {**ids, "s0": [3, 11, 18]})
    path = tmp_path / digest(b"s0") / "3" / "2" / "1"
    raw = path.read_bytes()
    path.write_bytes(raw + b"x")
    with pytest.raises(ValueError, match="byte size"):
        load(tmp_path, plan, ids)
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match="changed capsule layer"):
        load(tmp_path, plan, ids)


@pytest.mark.parametrize(("rows", "enabled", "dense", "slice_copies", "error"), [
    ([2, 3, 4], True, True, 4, None),
    ([5], True, True, 4, None),
    ([2, 3, 4], False, True, 0, None),
    ([2, 3, 4], True, False, 3, None),
    ([2, 4, 5], True, True, 0, None),
    ([4, 2, 3], True, True, 0, None),
    ([2, 2, 3], True, True, 0, "duplicate"),
    ([6, 7, 8], True, True, 0, "out-of-range"),
])
def test_contiguous_cpu_copy_preserves_mapping_and_qualification(
        tmp_path, monkeypatch, rows, enabled, dense, slice_copies, error):
    count = len(rows)
    plan, ids = sealed(tmp_path, rows=count)
    cache = load(tmp_path, plan, ids, cpu_contiguous_copy=enabled)
    source_before = [t.clone() for layer in range(2) for t in cache.get("s0", layer)]
    dst = [torch.full((8, 1, 2), -1, dtype=torch.bfloat16) for _ in range(6)]
    if not dense:
        dst[0] = torch.full((8, 1, 4), -1, dtype=torch.bfloat16)[..., ::2]
    main = SimpleNamespace(k_buffer=dst[:2], v_buffer=dst[2:4])
    pool = SimpleNamespace(get_index_k_buffer=dst[4:].__getitem__)
    main_rows, index_rows = torch.tensor(rows), torch.arange(1, 1 + count)
    calls = []
    copy, scatter = torch.Tensor.copy_, torch.Tensor.index_copy_

    def traced_copy(self, source, *args, **kwargs):
        calls.append("slice")
        return copy(self, source, *args, **kwargs)

    def traced_scatter(self, dim, index, source, *args, **kwargs):
        calls.append("index")
        return scatter(self, dim, index, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", traced_copy)
    monkeypatch.setattr(torch.Tensor, "index_copy_", traced_scatter)
    live = dict(rid="live0", source_rid="s0", sha=digest(b"s0"))

    def restore(entry, rid="s0", *, readback=True):
        return cache.restore(entry, 3, ids[rid], main, pool, main_rows, index_rows, readback=readback)

    if error:
        with pytest.raises(ValueError, match=error):
            restore(live)
        assert calls == []
        assert all(bool((part == -1).all()) for part in dst)
        return

    with pytest.raises(ValueError, match="qualification"):
        restore(live, readback=False)
    assert restore(live) == (17, -0.25)
    assert calls.count("slice") == slice_copies
    assert calls.count("index") == 6 - slice_copies
    with pytest.raises(ValueError, match="all sources"):
        cache.allow_nonreadback()
    restore(dict(rid="s1", sha=digest(b"s1")), "s1")
    cache.allow_nonreadback()
    assert restore(live, readback=False) == (17, -0.25)
    for layer in range(2):
        for part, locations in enumerate((main_rows, main_rows, index_rows)):
            target = dst[2 * part + layer]
            source = cache.get("s0", layer)[part]
            assert torch.equal(target[locations].view(torch.uint8), source.view(torch.uint8))
            assert torch.equal(source, source_before[3 * layer + part])
            assert all(bool((target[i] == -1).all()) for i in set(range(8)) - set(locations.tolist()))


@pytest.mark.parametrize(("max_runs", "strided", "expected_runs"), [(2, False, 4), (1, False, 0), (2, True, 3)])
def test_run_copy_restores_fragmented_128_dim_main_once_per_request(
        tmp_path, monkeypatch, max_runs, strided, expected_runs):
    from benchmarks import minimax_arrival_cache as mod

    plan, ids = sealed(tmp_path, rows=4, head_dim=128)
    cache = ArrivalCache._load(tmp_path, plan, 3, ids, max_bytes=13_824, pin_memory=False,
                               layers=2, head_dim=128, bank_size=2,
                               cpu_contiguous_copy=True, cpu_main_copy_max_runs=max_runs)
    plan_calls = []
    original_plan = mod.plan_cpu_main_copy

    def observed_plan(*args, **kwargs):
        plan_calls.append(kwargs)
        return original_plan(*args, **kwargs)

    monkeypatch.setattr(mod, "plan_cpu_main_copy", observed_plan)
    buffers = [[torch.full((10, 1, 128), -1, dtype=torch.bfloat16) for _ in range(2)]
               for _ in range(3)]
    if strided:
        buffers[0][0] = torch.full((10, 1, 256), -1, dtype=torch.bfloat16)[..., ::2]
    main = SimpleNamespace(k_buffer=buffers[0], v_buffer=buffers[1])
    pool = SimpleNamespace(get_index_k_buffer=buffers[2].__getitem__)
    rows, index = torch.tensor([6, 7, 2, 3]), torch.tensor([3, 5, 7, 9])
    live = dict(rid="live0", sha=digest(b"s0"))
    assert cache.restore(live, 3, ids["s0"], main, pool, rows, index) == (17, -0.25)
    assert plan_calls == [dict(target_rows=10, max_runs=max_runs)]
    assert cache.cpu_main_copy_stats == dict(requests=1, fast_tensor_copies=0,
                                            run_tensor_copies=expected_runs,
                                            scatter_tensor_copies=4 - expected_runs)
    for layer in range(2):
        for part, locations in enumerate((rows, rows, index)):
            target = buffers[part][layer]
            source = cache.get("s0", layer)[part]
            assert torch.equal(target[locations].view(torch.uint8), source.view(torch.uint8))
            untouched = [i for i in range(10) if i not in locations.tolist()]
            assert bool((target[untouched] == -1).all())
