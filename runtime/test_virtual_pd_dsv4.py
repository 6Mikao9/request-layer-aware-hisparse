from types import SimpleNamespace as NS

import pytest
import torch

from runtime.virtual_pd_dsv4 import regions, transfer_rank


def infos(tensors):
    return (
        [t.data_ptr() for t in tensors],
        [t.nbytes for t in tensors],
        [t[0].nbytes for t in tensors],
    )


def fixture(length, host=False):
    def tensor():
        return torch.randint(0, 255, (10, 16), dtype=torch.uint8)

    c4, c128, index, swa, rolling, rolling_index, ring, mark = [
        tensor() for _ in range(8)
    ]

    def state(t, ratio, scoped):
        return NS(
            request_scoped=scoped,
            ratio=ratio,
            ring_size=1,
            online=True,
            kv_score_buffer=NS(kv_score=t),
        )

    pool = NS(
        _unified_kv=False,
        request_window=None,
        uniform_fp8=False,
        _stage_start=0,
        _stage_end=3,
        compression_ratios=[0, 4, 128],
        page_size=128,
        swa_page_size=128,
        sliding_window=128,
        dtype=torch.uint8,
        kv_pools={
            4: NS(kv_buffer=[c4], kv_layout="v4"),
            128: NS(kv_buffer=[c128], kv_layout="v4"),
        },
        index_pools={4: NS(contiguous_page_row_buffers=lambda: [index])},
        swa_kv_pool=NS(kv_buffer=[swa]),
        swa_valid_from=mark,
        compress_state_pools=[None, state(rolling, 4, False), state(ring, 128, True)],
        indexer_compress_state_pools=[None, state(rolling_index, 4, False), None],
        get_contiguous_buf_infos=lambda: infos([c4, index, c128]),
        get_state_buf_infos=lambda: infos([swa, rolling, rolling_index]),
        get_request_state_buf_infos=lambda: infos([ring]),
        request_state_transfer_indices=lambda slot, n: [slot],
        get_swa_valid_from_buf_infos=lambda: infos([mark]),
    )
    slot = 1 if host else 0
    logical = torch.arange(length) + (4 if host else 1) * 128
    allocator = NS(
        page_size=128,
        get_kvcache=lambda: pool,
        translate_swa_indices_for_transfer=lambda ids: ids + 128,
    )
    coord = None
    if host:
        data = tensor()
        hp = NS(
            data_refs=[data],
            layout="layer_first",
            get_contiguous_buf_infos=lambda: infos([data]),
        )
        coord = NS(
            mem_pool_host=hp,
            is_dsv4_hisparse=True,
            compress_ratio=4,
            host_token_len=lambda n: n // 4,
            req_to_host_pool=torch.arange(length // 4).repeat(2, 1),
        )
    sched = NS(
        token_to_kv_pool_allocator=allocator,
        sliding_window_size=128,
        req_to_token_pool=NS(req_to_token=logical.repeat(2, 1)),
        hisparse_coordinator=coord,
    )
    req = NS(kv=NS(req_pool_idx=slot), origin_input_ids=list(range(length)))
    return sched, req


@pytest.mark.parametrize("n", [3, 4, 127, 128, 129, 257, 511])
def test_all_regions_use_destination_allocation(tmp_path, n):
    p, pr = fixture(n)
    d, dr = fixture(n, True)
    path = tmp_path / "shard.pt"
    identity = (1, "revision", 0, 1, "request", n, "digest", 3)
    transfer_rank(p, pr, path, identity, load=False)
    before = d.token_to_kv_pool_allocator.get_kvcache().kv_pools[4].kv_buffer[0].clone()
    transfer_rank(d, dr, path, identity, load=True)
    src = {k: t[idx] for k, t, idx in regions(p, pr)}
    for k, t, idx in regions(d, dr):
        assert torch.equal(src[k], t[idx])
    assert len(src["kv", 4, 0]) == (n // 4 + 31) // 32
    assert len(src["kv", 128, 0]) == n // 128
    assert torch.equal(
        before, d.token_to_kv_pool_allocator.get_kvcache().kv_pools[4].kv_buffer[0]
    )
    with pytest.raises(ValueError, match="identity"):
        transfer_rank(d, dr, path, identity[:-1] + (123,), load=True)
