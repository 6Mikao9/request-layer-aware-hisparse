from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from benchmarks.minimax_native_tp8_capsule import (
    compact,
    digest,
    record,
    restore,
    seal,
    slices,
)


def test_ragged_order():
    assert list(slices(["x", "y"], [2, 0], [1, 2], 3)) == [
        ("x", 2, slice(0, 1)),
        ("y", 0, slice(1, 3)),
    ]
    with pytest.raises(ValueError):
        list(slices(["x"], [0], [1], 2))


def test_same_rank_tail_and_tamper():
    ids = [11, 12, 13]
    entry = dict(rid="r", sha="selector")
    tokens = [9] * 513
    response = dict(
        output_ids=tokens, meta_info=dict(id="r", output_token_logprobs=[[-1, 9]])
    )

    class MiniMaxSparseKVPool:
        _enable_hisparse = False
        page_size = 128
        main_pool = NS(head_num=1)
        index_k_layer_id_mapping = list(range(60))
        index_kv_layer_id_mapping = {}

        def get_key_buffer(self, layer):
            return self.base + layer

        def get_value_buffer(self, layer):
            return self.base + layer + 1

        def get_index_k_buffer(self, layer):
            return self.base + layer + 2

    p = MiniMaxSparseKVPool()
    runner = NS(dtype=torch.bfloat16, token_to_kv_pool=p)
    with (
        TemporaryDirectory() as tmp,
        patch("torch.distributed.get_world_size", return_value=8),
    ):
        root = Path(tmp)
        for rank in range(8):
            p.base = (
                (torch.arange(5)[:, None, None] + rank * 8)
                .expand(-1, 1, 128)
                .bfloat16()
            )
            with patch("torch.distributed.get_rank", return_value=rank):
                for prefix, loc in [(0, [3, 1]), (2, [4])]:
                    b = NS(
                        rids=["r"],
                        input_ids=torch.tensor(ids[prefix : prefix + len(loc)]),
                        out_cache_loc=torch.tensor(loc),
                        extend_prefix_lens_cpu=[prefix],
                        extend_seq_lens_cpu=[len(loc)],
                    )
                    record(runner, b, root, {"r"})
        h = seal(root, [entry], [ids], [response], "frozen")

        def buffers():
            return [torch.zeros((5, 1, 128), dtype=torch.bfloat16) for _ in range(60)]

        main = NS(k_buffer=buffers(), v_buffer=buffers())
        idx = buffers()
        pool = NS(get_index_k_buffer=idx.__getitem__)
        for rank in (0, 1):
            assert restore(
                root, h, entry, rank, ids, main, pool, torch.tensor([1, 4, 2])
            ) == (9, -1)
            assert main.k_buffer[59][2, 0, 0] == rank * 8 + 4 + 59
            assert main.v_buffer[59][2, 0, 0] == rank * 8 + 4 + 60
            assert idx[59][2, 0, 0] == rank * 8 + 4 + 61
        # Native HiSparse uses independent CPU main offsets (including row 0)
        # and device logical slots for its index.
        restore(
            root,
            h,
            entry,
            1,
            ids,
            main,
            pool,
            torch.tensor([0, 4, 2]),
            torch.tensor([4, 1, 3]),
        )
        assert main.k_buffer[0][0, 0, 0] == 11
        assert idx[0][4, 0, 0] == 13
        assert idx[0][3, 0, 0] == 14
        path = root / digest(b"r") / "1" / "2" / "59"
        path.write_bytes(bytes(path.stat().st_size))
        with pytest.raises(ValueError, match="changed private"):
            restore(root, h, entry, 1, ids, main, pool, torch.tensor([1, 4, 2]))


def test_nonzero_level_resident_history_full_readback():
    from benchmarks.minimax_native_tp8_capsule import verify_resident_history
    from runtime.elastic_kv import RESIDENT

    n = 260
    table = torch.arange(1, n + 1).view(1, -1)
    host = torch.arange(n).flip(0).view(1, -1)
    cpu = torch.arange(n).bfloat16().reshape(-1, 1, 1)
    gpu = torch.zeros(n + 5, 1, 1, dtype=torch.bfloat16)
    gpu[table[0] + 3] = cpu[host[0]]
    kv = NS(
        c=NS(req_to_token_pool=NS(req_to_token=table), req_to_host_pool=host),
        rows=NS(k=[gpu], v=[gpu], host=NS(k_buffer=[cpu], v_buffer=[cpu])),
        layers=[41],
        mode=[RESIDENT],
        hot_offset=[3],
    )
    req = NS(origin_input_ids=[7] * n, kv=NS(req_pool_idx=0))
    assert verify_resident_history(kv, [req]) == dict(
        layers=[41], prompt_rows=n, compared_kv_rows=2 * n
    )
    gpu[table[0, 155] + 3] = 0
    with pytest.raises(ValueError, match="differs"):
        verify_resident_history(kv, [req])
