from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks.minimax_arrival_cache import ArrivalCache
from benchmarks.minimax_native_tp8_capsule import digest
from benchmarks.test_minimax_arrival_cache import sealed


def fixture(root):
    plan, ids = sealed(root, rows=4, head_dim=128)
    cache = ArrivalCache._load(root, plan, 3, ids, max_bytes=13_824, pin_memory=False,
                               layers=2, head_dim=128, bank_size=2, cpu_main_copy_max_runs=2)
    parts = [[torch.full((12, 1, 128), -1, dtype=torch.bfloat16) for _ in range(2)]
             for _ in range(3)]
    main = NS(k_buffer=parts[0], v_buffer=parts[1])
    pool = NS(get_index_k_buffer=parts[2].__getitem__)
    return NS(cache=cache, ids=ids, parts=parts, main=main, pool=pool,
              entry=dict(rid="live0", source_rid="s0", sha=digest(b"s0")),
              rows=torch.tensor([8, 9, 1, 2]), index=torch.tensor([2, 4, 6, 8]))


def prepare(f, *, entry=None, ids=None, rows=None):
    return f.cache.prepare_cpu_main(f.entry if entry is None else entry, 3,
                                    f.ids["s0"] if ids is None else ids, f.main,
                                    f.rows if rows is None else rows)


def restore(f, ticket, *, readback=True):
    return f.cache.restore(f.entry, 3, f.ids["s0"], f.main, f.pool, f.rows, f.index,
                           readback=readback, cpu_ticket=ticket)


def test_ticket_restores_all_bytes_once_and_qualification_still_reads_main(tmp_path, monkeypatch):
    f = fixture(tmp_path)
    source = [[value.clone() for value in f.cache.get("s0", i)] for i in range(2)]
    ticket = prepare(f)
    assert ticket.copy() is ticket
    with pytest.raises(RuntimeError, match="more than once"):
        ticket.copy()
    assert all(bool((part == -1).all()) for part in f.parts[2])

    copied, read = [], []
    scatter, gather = torch.Tensor.index_copy_, torch.Tensor.index_select
    main_ptrs = {value.data_ptr() for part in f.parts[:2] for value in part}

    def observed_scatter(dst, *args, **kwargs):
        copied.append(dst.data_ptr())
        return scatter(dst, *args, **kwargs)

    def observed_gather(src, *args, **kwargs):
        read.append(src.data_ptr())
        return gather(src, *args, **kwargs)

    def unexpected_copy(*_args, **_kwargs):
        pytest.fail("scheduler copied CPU main KV again")

    monkeypatch.setattr(torch.Tensor, "index_copy_", observed_scatter)
    monkeypatch.setattr(torch.Tensor, "index_select", observed_gather)
    monkeypatch.setattr(torch.Tensor, "copy_", unexpected_copy)
    assert restore(f, ticket) == (17, -0.25)
    assert copied == [value.data_ptr() for value in f.parts[2]]
    assert main_ptrs <= set(read)
    assert len(read) == 6
    assert f.cache.cpu_main_copy_stats["run_tensor_copies"] == 4
    for layer in range(2):
        for part, rows in enumerate((f.rows, f.rows, f.index)):
            target = f.parts[part][layer]
            assert torch.equal(target[rows].view(torch.uint8), source[layer][part].view(torch.uint8))
            assert torch.equal(f.cache.get("s0", layer)[part], source[layer][part])
            assert bool((target[[i for i in range(12) if i not in rows.tolist()]] == -1).all())
    with pytest.raises(ValueError, match="reused"):
        restore(f, ticket)


@pytest.mark.parametrize("change", ["incomplete", "row_order", "target_buffer"])
def test_ticket_rejects_wrong_commit_before_index_is_written(tmp_path, change):
    f = fixture(tmp_path)
    ticket = prepare(f)
    if change != "incomplete":
        ticket.copy()
    if change == "row_order":
        f.rows = f.rows.flip(0)
    elif change == "target_buffer":
        f.main.v_buffer[1] = f.main.v_buffer[1].clone()
    with pytest.raises(ValueError, match="another allocation"):
        restore(f, ticket)
    assert all(bool((part == -1).all()) for part in f.parts[2])


def test_bad_source_or_overlapping_destination_rejected_before_cpu_write(tmp_path):
    f = fixture(tmp_path)
    with pytest.raises(ValueError, match="input or selector"):
        prepare(f, ids=f.ids["s1"])
    with pytest.raises(ValueError, match="not bound"):
        prepare(f, entry=dict(f.entry, source_rid="s1"))
    with pytest.raises(ValueError, match="duplicate"):
        prepare(f, rows=torch.tensor([1, 1, 2, 3]))
    f.main.v_buffer[0] = f.main.k_buffer[0]
    with pytest.raises(ValueError, match="alias"):
        prepare(f)
    assert all(bool((part == -1).all()) for values in f.parts for part in values)


def test_bytewise_qualification_detects_corrupted_background_write(tmp_path):
    f = fixture(tmp_path)
    ticket = prepare(f).copy()
    f.main.k_buffer[0][f.rows[0]].zero_()
    with pytest.raises(ValueError, match="bytewise readback"):
        restore(f, ticket)
    with pytest.raises(ValueError, match="all sources"):
        f.cache.allow_nonreadback()


def test_qualified_nonreadback_import_does_not_gather_or_recopymain(tmp_path, monkeypatch):
    f = fixture(tmp_path)
    restore(f, prepare(f).copy())
    other = dict(rid="s1", sha=digest(b"s1"))
    f.cache.restore(other, 3, f.ids["s1"], f.main, f.pool, f.rows, f.index)
    f.cache.allow_nonreadback()
    ticket = f.cache.prepare_cpu_main(f.entry, 3, f.ids["s0"], f.main, f.rows, readback=False).copy()
    original = torch.Tensor.index_copy_
    index_ptrs = {part.data_ptr() for part in f.parts[2]}

    def scatter(index_dst, *args, **kwargs):
        assert index_dst.data_ptr() in index_ptrs
        return original(index_dst, *args, **kwargs)

    def unexpected(*_args, **_kwargs):
        pytest.fail("qualified import read back or recopied CPU main KV")

    monkeypatch.setattr(torch.Tensor, "index_copy_", scatter)
    monkeypatch.setattr(torch.Tensor, "index_select", unexpected)
    monkeypatch.setattr(torch.Tensor, "copy_", unexpected)
    assert restore(f, ticket, readback=False) == (17, -0.25)
