"""CPU regression of the TP4/8 MiniMax host writer and shared event contract."""
from pathlib import Path
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from benchmarks import vllm_minimax_host as h


def config(tp, model="MiniMaxM3SparseForCausalLM"):
    text = NS(architectures=[model], num_hidden_layers=60, num_key_value_heads=4,
              head_dim=128, hidden_size=6144, num_attention_heads=64)
    return NS(model_config=NS(hf_text_config=text), parallel_config=NS(tensor_parallel_size=tp),
              attention_config=NS(hisparse_config=NS(host_pool_gib=16)))


class MiniMaxHost(unittest.TestCase):
    def test_sharded_payload_and_host_budget(self):
        import sys
        for tp in (4, 8):
            cfg = config(tp)
            regions, values = {}, {}
            for rank in range(tp):
                with patch.dict(sys.modules, {"vllm.distributed": NS(get_tensor_model_parallel_rank=lambda: rank)}):
                    suffix, owners = h.allocation(cfg)
                region = regions.setdefault(suffix, NS(_minimax_owner=owners, total_size_bytes=4 << 30))
                if h.writer(region, rank):
                    values[suffix] = bytes([rank // (tp // 4)] * 16)
                self.assertEqual(values[suffix], bytes([rank // (tp // 4)] * 16))
                self.assertEqual(h.report(region, cfg)["total_physical_bytes"], 16 << 30)
            self.assertEqual(len(regions), 4)
            self.assertEqual(h.pool_bytes(cfg, 16 << 30, True), 4 << 30)
            self.assertEqual(h.pool_bytes(cfg, 16 << 30, False), (16 << 30)//tp)

    def test_mla_and_private_paths(self):
        cfg = config(8, "GlmMoeDsaForCausalLM")
        self.assertIsNone(h.groups(cfg, True))
        self.assertEqual(h.pool_bytes(cfg, 16 << 30, True), 16 << 30)
        self.assertTrue(h.writer(None, 7))
        self.assertFalse(h.writer(NS(), 7))
        self.assertEqual(h.exchange(NS(), None, NS(broadcast_object=lambda payload, src: src)), 0)

    def test_all_rank_receipts_allow_follower_creator_and_reject_alias(self):
        import json
        from tempfile import TemporaryDirectory
        leaders = [0, 2, 4, 6]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                lead = rank // 2 * 2
                r = NS(_minimax_owner=(lead, leaders), total_size_bytes=4 << 30)
                row = dict(h.report(r, config(8)), rank=rank, mmap_path=f"head{lead}",
                           is_writer=rank == lead, mmap_creator=rank != lead)
                (root/f"minimax-host-rank-{rank}.json").write_text(json.dumps(row))
            self.assertEqual(h.validate_receipts(root, 8)["writers"], leaders)
            for rank in (2, 3):
                path = root/f"minimax-host-rank-{rank}.json"
                row = json.loads(path.read_bytes())
                path.write_text(json.dumps(dict(row, mmap_path="head0")))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                h.validate_receipts(root, 8)

    def test_ipc_handle_tracks_matching_head(self):
        leaders = (0, 2, 4, 6)
        wire = [("a"+str(i), "b"+str(i)) if i in leaders else None for i in range(8)]
        group = NS(world_size=8, cpu_group=object())
        for rank in range(8):
            owner = rank//2*2
            region = NS(_minimax_owner=(owner, leaders))
            def gather(dest, send, *, group):
                self.assertIs(send, wire[rank])
                dest[:] = wire
            with patch("torch.distributed.all_gather_object", side_effect=gather):
                self.assertEqual(h.exchange(region, wire[rank], group), wire[owner])

    @unittest.skipUnless(os.environ.get("R29_PD_SOURCE"), "requires pinned r29 source")
    def test_pinned_runtime_and_worker(self):
        root = Path(os.environ["R29_PD_SOURCE"])
        for name in h.PINS:
            path = root / (name.replace(".", "/")+".py")
            raw = path.read_bytes()
            compile(h.patch(name, raw), str(path), "exec")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                h.patch(name, raw+b" ")
