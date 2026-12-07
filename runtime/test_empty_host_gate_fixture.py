"""Allocation-only checks run against the fixed image's real HiSparse method."""

from types import SimpleNamespace as NS

import pytest
import torch

from runtime.elastic_kv import ElasticKV, RESIDENT, OFFLOADED, FLUSHED
from runtime.empty_host_gate_fixture import make_host


def fixture():
    pytest.importorskip("sglang.srt.mem_cache.pool_host.hisparse")
    host = make_host(torch, torch.full((1024, 1, 4), -99, dtype=torch.bfloat16),
                     torch.full((1024, 1, 4), -99, dtype=torch.bfloat16))
    table, allocated = torch.full((2, 512), -1, dtype=torch.int64), torch.zeros(2, dtype=torch.int64)
    for slot, length in enumerate((126, 255)):
        host.alloc_paged_token_slots(table, allocated, slot, 0, length)
    c = NS(mem_pool_host=host, req_to_host_pool=table, req_to_host_pool_allocated_len=allocated,
           _has_pending_backup=True, _backup_done_event=object())
    kv = NS(through=False, written=[RESIDENT], managed=(0,), c=c, torch=torch, hosted={0: 126, 1: 255})
    return kv


def test_real_native_page_mapping_matches_baseline_without_advancing_backup():
    base, candidate = fixture(), fixture()
    pending = candidate.c._backup_done_event
    before = len(candidate.c.mem_pool_host.calls)
    for step in range(10):
        records = [126 + step, 255 + step]
        for slot, record in enumerate(records):
            c = base.c
            c.mem_pool_host.alloc_paged_token_slots(c.req_to_host_pool, c.req_to_host_pool_allocated_len,
                                                  slot, record, 1)
        assert ElasticKV.try_reserve_without_writeback(candidate, [0, 1], records)
        assert torch.equal(base.c.req_to_host_pool, candidate.c.req_to_host_pool)
        assert torch.equal(base.c.req_to_host_pool_allocated_len, candidate.c.req_to_host_pool_allocated_len)
    assert len(candidate.c.mem_pool_host.calls) - before == 2
    assert candidate.c.mem_pool_host.page_allocations == base.c.mem_pool_host.page_allocations
    assert candidate.hosted == {0: 126, 1: 255}
    assert candidate.c._has_pending_backup and candidate.c._backup_done_event is pending
    assert torch.all(candidate.c.mem_pool_host.k_buffer[0] == -99)
    assert torch.all(candidate.c.mem_pool_host.v_buffer[0] == -99)


def test_decline_before_partial_reservation_and_on_nonresident_previous_write():
    kv = fixture()
    before = len(kv.c.mem_pool_host.calls)
    assert not ElasticKV.try_reserve_without_writeback(kv, [0, 1], [128, 257])
    assert len(kv.c.mem_pool_host.calls) == before
    for mode in (OFFLOADED, FLUSHED):
        kv.written = [mode]
        assert not ElasticKV.try_reserve_without_writeback(kv, [0], [128])
    kv.written, kv.through = [RESIDENT], True
    assert not ElasticKV.try_reserve_without_writeback(kv, [0], [128])
    assert len(kv.c.mem_pool_host.calls) == before
