import dataclasses
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmarks.vllm_test_geometry_fixtures import minimax_config
from benchmarks.vllm_hma_ssd import Identity, capture, region_keys, restore


class Payload(unittest.TestCase):
    def test_restart_and_reallocated_rows(self):
        identity = Identity(*(["a"*64]*4), 2, 42)
        src = np.arange(30,dtype=np.uint8).reshape(5,6)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                capture(root,identity,rank,{key:(src+rank,[3,1]) for key in region_keys()})
            dest = {key:(np.zeros_like(src),[0,4]) for key in region_keys()}
            self.assertEqual(restore(root,identity,7,dest),42)
            np.testing.assert_array_equal(dest["index",59][0][[0,4]],src[[3,1]]+7)
            with self.assertRaisesRegex(ValueError,"boundary"):
                restore(root,dataclasses.replace(identity,first_token=1),7,dest)
            (root/"rank-7/main-0").write_bytes(bytes(12))
            with self.assertRaisesRegex(ValueError,"readback"):
                restore(root,identity,7,dest)


    def test_r29_mixed_history_and_partial_tail(self):
        from types import SimpleNamespace as N
        from benchmarks.vllm_hma_ssd import source_pages
        block = N(is_null=False,block_id=23)
        resident = N(block_size=2,get_resident_page=lambda rid,p: block if p==1 else None)
        coord=N(resident_managers=[resident],host_manager=N(req_to_blocks={"r":[block]}),pages_per_host_block=4,
                _get_request_state=lambda rid:N(pending_pages={},valid_pages={0}))
        self.assertEqual([p["source"] for p in source_pages(coord,"r",3)],["host","resident"])
        resident.get_resident_page=lambda rid,p:None
        with self.assertRaisesRegex(ValueError,"partial tail"):
            source_pages(coord,"r",3)

    def test_producer_native_block_ids(self):
        from benchmarks.vllm_hma_producer import physical_rows
        self.assertEqual(physical_rows([3,5],3,2,1,8),[6,7,10])
        for pages in ([0,3],[3,3],[8,3],[3]):
            with self.assertRaises(ValueError):
                physical_rows(pages,3,2,1,8)

    def test_producer_launch_pins_actual_request_model_and_world(self):
        from benchmarks.vllm_hma_producer import producer_command
        cmd = producer_command(["vllm","serve","old","--tp-size=2","--max-num-seqs","4"], "/new")
        self.assertEqual(cmd, ["vllm","serve","/new","--tensor-parallel-size=8","--max-num-seqs","1","--no-enable-prefix-caching"])
        with self.assertRaises(ValueError):
            producer_command(["vllm","serve","old","--kv-transfer-config={}"], "/new")

    def test_v2_registered_rows_match_resident_and_indexer_layouts(self):
        import torch
        from types import SimpleNamespace as N
        from benchmarks.vllm_hma_producer import registered_rows
        names = [f"model.layers.{i}.self_attn" for i in range(60)]
        def group(kind, role, suffix):
            return N(kv_cache_spec=type(kind, (), {})(), role=N(value=role),
                     layer_names=[n+suffix for n in names])
        groups = [group("FullAttentionSpec","hisparse_source",""),
                  group("HiSparseHotSpec","default",".hot"),
                  group("HiSparseResidentSpec","default",".resident"),
                  group("MLAAttentionSpec","hisparse_indexer",".index")]
        sizes = [2]*4
        pages = [N(gpu=torch.tensor([[2,1]])) for _ in groups]
        tables = N(kernel_block_sizes=sizes, num_blocks=N(np=np.full((4,1),2)),
                   block_tables=pages, blocks_per_kv_block=[1]*4)
        worker = N(vllm_config=N(model_config=N(hf_text_config=minimax_config()["text_config"])),kv_cache_config=N(kv_cache_groups=groups), block_tables=tables)
        caches = {}
        for g,shape in zip(groups[2:],[(3,2,256),(3,1,2,128)]):
            tensor=torch.arange(np.prod(shape),dtype=torch.int32).to(torch.bfloat16).reshape(shape)
            caches.update(dict.fromkeys(g.layer_names,tensor))
        rows,_=registered_rows(worker,caches,0,3)
        self.assertEqual(len(rows),120)
        for field,width in [("main",512),("index",256)]:
            view,slots=rows[field,59]
            self.assertEqual(slots,[4,5,2])
            self.assertEqual(view[slots].shape,(3,width))
