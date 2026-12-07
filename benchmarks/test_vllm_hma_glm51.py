import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest
import numpy as np
import torch
from benchmarks.vllm_hma_ssd import Identity, capture
from benchmarks.vllm_hma_geometry import geometry, registered_tensor
from benchmarks.vllm_hma_producer import registered_rows
from benchmarks.test_vllm_hma_wave import worker_functions


class GlmNative(unittest.TestCase):
    def test_real_geometry_index_leaders_partial_tail_and_host_only_rows(self):
        cfg=dict(architectures=["GlmMoeDsaForCausalLM"],num_hidden_layers=78,
                 kv_lora_rank=512,qk_rope_head_dim=64,index_head_dim=128,
                 index_topk_pattern="FS"*39)
        g=geometry(cfg)
        self.assertEqual((g.layers,len(g.index_layers),len(g.keys())),(78,39,117))
        names=lambda layers,suffix:[f"model.layers.{i}.attn.{suffix}" for i in layers]
        main=names(range(78),"resident")
        idx=names(range(0,78,2),"index")
        groups=[N(kv_cache_spec=type("HiSparseResidentSpec",(),{})(),role=N(value="default"),layer_names=main),
                N(kv_cache_spec=object(),role=N(value="hisparse_indexer"),layer_names=idx)]
        tables=N(kernel_block_sizes=[2,2],num_blocks=N(np=np.array([[2],[2]])),
                 block_tables=[N(gpu=torch.tensor([[2,1]]))]*2,blocks_per_kv_block=[1,1])
        worker=N(vllm_config=N(model_config=N(hf_text_config=N(**cfg))),
                 kv_cache_config=N(kv_cache_groups=groups),block_tables=tables)
        latent=torch.arange(3*2*576).to(torch.bfloat16).reshape(3,2,576)
        packed=torch.arange(3*2*132).to(torch.uint8).reshape(3,2,1,132)
        caches=dict.fromkeys(main,latent)|dict.fromkeys(idx,packed)
        rows,layout=registered_rows(worker,caches,0,3)
        ident=Identity("a"*64,"b"*64,layout,"c"*64,3,7)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            capture(root,ident,0,rows,g)
            dest={key:(np.zeros((6,view.shape[1]),np.uint8),np.array([-1,-1,2] if key[0]=="main" else [0,1,2]))
                  for key,(view,_) in rows.items()}
            hosts={i:(np.zeros((6,1152),np.uint8),np.array([3,4,5]),False) for i in range(78)}
            transfer=worker_functions()["transfer"]
            for verify in (False,True):
                transfer(root/"rank-0",ident,dest,hosts,0,verify,g)
            np.testing.assert_equal(dest["index",76][0][:3,-4:],packed.view(3,264)[:,256:].reshape(6,4)[[4,5,2]].numpy())
            np.testing.assert_equal(hosts[77][0][3:6],latent.view(torch.uint8).view(6,1152)[[4,5,2]].numpy())
            self.assertEqual(json.loads((root/"rank-0/receipt.json").read_bytes())["schema"],g.schema)
        with self.assertRaises(ValueError):
            registered_tensor(packed.view(torch.float32),"index",2,g)

    def test_deployed_model_default_has_156_regions_and_metadata_preflight(self):
        import os
        from benchmarks.vllm_hma_geometry import preflight
        if not os.getenv("GLM51_MODEL_METADATA"):
            self.skipTest("set GLM51_MODEL_METADATA to the sealed checkpoint metadata directory")
        result=preflight(Path(os.environ["GLM51_MODEL_METADATA"]),metadata_only=True)
        self.assertEqual((result["rank_regions"],result["weight_shards"],result["routed_expert_instances"]),(156,81,19200))
