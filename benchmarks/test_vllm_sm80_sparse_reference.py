import unittest
from types import SimpleNamespace as N
import torch
from benchmarks.vllm_sm80_sparse_reference import glm51_bf16,v4_decode


class NativeConsumer(unittest.TestCase):
    def test_glm_post_resolve_holes_and_padding(self):
        cache=torch.zeros(3,1,576,dtype=torch.bfloat16)
        cache[2].fill_(6)
        q=torch.zeros(2,2,576,dtype=cache.dtype)
        ids=torch.tensor([[-1,2,-1,0],[2,-1,-1,-1]])
        out,_=glm51_bf16(N(need_to_return_lse_for_decode=False,softmax_scale=1),
                         q,cache,ids,torch.tensor([2,0]),actual_num_heads=1,resolved_counts=True)
        torch.testing.assert_close(out[0],torch.full_like(out[0],3))
        torch.testing.assert_close(out[1],torch.zeros_like(out[1]))

    def test_prefix_and_resolver_count_have_distinct_hole_semantics(self):
        from benchmarks.vllm_sm80_sparse_reference import selected_slots
        ids=torch.tensor([[2,-1,3,7,8]])
        n=torch.tensor([2])
        self.assertEqual(selected_slots(ids,n).tolist(),[[True,False,False,False,False]])
        self.assertEqual(selected_slots(ids,n,resolved_counts=True).tolist(),[[True,False,True,False,False]])

    def test_v4_two_pool_padded_block_scales_rope_and_sink(self):
        base=torch.zeros(3,1200,dtype=torch.uint8)
        page=base[:,:1168].view(3,2,1,584)
        # Physical row 3 is page 1, offset 1; seven UE8M0 exponents follow both records.
        base[1,576:1024]=0x38
        base[1,1024:1152]=torch.full((64,),6,dtype=torch.bfloat16).view(torch.uint8)
        base[1,1160:1167]=128
        other=page.clone()
        q=torch.zeros(1,1,2,512,dtype=torch.bfloat16)
        out=torch.empty_like(q)
        args=dict(q=q,k_cache=page,block_table=None,head_dim_v=512,tile_scheduler_metadata=None,
                  cache_seqlens=None,is_fp8_kvcache=True,indices=torch.tensor([[[3,-1]]]),
                  topk_length=torch.tensor([1]),softmax_scale=1,attn_sink=torch.zeros(2),
                  extra_k_cache=other,extra_indices_in_kvcache=torch.tensor([[[3]]]),
                  extra_topk_length=torch.tensor([1]),out=out)
        result,_=v4_decode(**args)
        torch.testing.assert_close(result[...,:448],torch.full_like(result[...,:448],4/3))
        torch.testing.assert_close(result[...,448:],torch.full_like(result[...,448:],4))

    def test_r29_hma_graph_branch_keeps_swa_padding_out_of_compressed_set(self):
        import ast
        import os
        from pathlib import Path
        from benchmarks.vllm_sm80_sparse_reference import patched_source
        if not os.getenv("VLLM_R29_SOURCE"):
            self.skipTest("set VLLM_R29_SOURCE to the r29 package directory")
        source=(Path(os.environ["VLLM_R29_SOURCE"])/"models/deepseek_v4/nvidia/flashmla.py").read_bytes()
        for candidate in (True,False):
            tree=ast.parse(patched_source("v4",source,candidate=candidate))
            methods=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name in
                     ("_dense_sparse_mla_attention","_dequantize_indexed_k_rows","_forward_decode")]
            scope=dict(torch=torch,os=os,current_platform=N(get_device_capability=lambda:N(major=8)))
            import __future__
            exec(compile(ast.Module(body=methods,type_ignores=[]),"r29","exec",
                         flags=__future__.annotations.compiler_flag),scope)
            k=torch.zeros(2,2,584,dtype=torch.uint8)
            flat=k.view(2,-1)
            flat[:,576:1024]=0x38
            flat[0,1160:1167]=128
            flat[1,1160:1167]=130
            swa=N(num_decodes=1,num_decode_tokens=1,is_valid_token=torch.tensor([True]),
                  block_size=2,decode_swa_indices=torch.tensor([[[1,999]]]),decode_swa_lens=torch.tensor([1]),
                  tile_sched_c4a=object(),tile_sched_c128a=object())
            sel=torch.tensor([[-1,3,999]])
            md=N(block_size=8,req_id_per_token=torch.tensor([0]),c128a_logical_decode_topk_indices=sel)
            for ratio in (4,128):
                md.block_size=ratio*2
                def swap(req,**kw):
                    torch.testing.assert_close(kw["logical_topk_indices"],sel)
                    return sel,torch.tensor([1])
                layer=N(compress_ratio=ratio,index_group=N(physical_kv_cache=lambda i:k),index_group_index=0,
                        topk_indices_buffer=sel,hisparse_cache=N(source_block_table=torch.tensor([[1]]),swap_in=swap),
                        scale=.1,attn_sink=torch.zeros(2),swa_cache_layer=N(kv_cache=k))
                q=torch.zeros(1,2,512,dtype=torch.bfloat16)
                out=torch.empty_like(q)
                scope["_forward_decode"](layer,q,k,swa,md,False,out)
                torch.testing.assert_close(out[...,:448],torch.full_like(out[...,:448],10/3))
