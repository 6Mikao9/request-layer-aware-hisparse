"""Run deterministic CPU or SM80 operator qualification with a fixed-address replay."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch

from benchmarks.vllm_sm80_sparse_reference import glm51_bf16, v4_decode, verify_loaded


def run(model, device, installed=False):
    cuda = device == "cuda"
    if cuda and torch.cuda.get_device_capability() != (8,0):
        raise ValueError("CUDA qualification targets SM80")
    if model == "glm51":
        q=torch.zeros(1,2,576,dtype=torch.bfloat16,device=device)
        k=torch.zeros(4,1,576,dtype=q.dtype,device=device)
        k[1].fill_(2)
        k[3].fill_(8)
        ids=torch.full((1,2048),-1,device=device,dtype=torch.int32)
        ids[...,0]=1
        ctx=SimpleNamespace(need_to_return_lse_for_decode=False,softmax_scale=.1)
        counts=torch.ones(1,dtype=torch.int32,device=device)
        call=lambda:glm51_bf16(ctx,q,k,ids,counts,resolved_counts=True)[0]
        if installed:
            from vllm.v1.attention.backends.mla.flashmla_sparse import FlashMLASparseImpl
            call=lambda:FlashMLASparseImpl._bf16_flash_mla_kernel(ctx,q,k,ids,counts,2)[0]
        old,new=2.,8.
    else:
        q=torch.zeros(1,1,2,512,dtype=torch.bfloat16,device=device)
        k=torch.zeros(2,2,1,584,dtype=torch.uint8,device=device)
        flat=k.view(2,-1)
        flat[:,576:1024]=0x38
        flat[0,1160:1167]=128
        flat[1,1160:1167]=130
        for page,latent in enumerate((2.,8.)):
            flat[page,1024:1152]=torch.full((64,),latent,dtype=torch.bfloat16,device=device).view(torch.uint8)
        ids=torch.tensor([[[1]]],device=device,dtype=torch.int32)
        params=dict(q=q,k_cache=k,block_table=None,head_dim_v=512,tile_scheduler_metadata=None,
                    cache_seqlens=None,is_fp8_kvcache=True,indices=ids,
                    topk_length=torch.ones(1,dtype=torch.int32,device=device),softmax_scale=.1,
                    attn_sink=torch.zeros(2,device=device),extra_k_cache=None,extra_topk_length=None,
                    extra_indices_in_kvcache=None,out=torch.empty_like(q))
        call=lambda:v4_decode(**params)[0]
        if installed:
            from vllm.models.deepseek_v4.nvidia.flashmla import DeepseekV4FlashMLAAttention
            # Exercise the real SM80 decode dispatch with one SWA-only query.
            ctx=SimpleNamespace(hisparse_cache=None,swa_cache_layer=SimpleNamespace(kv_cache=k.squeeze(2)),
                                compress_ratio=1,scale=.1,attn_sink=params["attn_sink"])
            md=SimpleNamespace(num_decodes=1,num_decode_tokens=1,block_size=2,decode_swa_indices=ids,
                               decode_swa_lens=params["topk_length"],tile_sched_swaonly=object())
            output=params["out"][:,0]
            def call():
                DeepseekV4FlashMLAAttention._forward_decode(ctx,q[:,0],None,md,None,True,output)
                return output
        old,new=1.,4.
    result=call()
    torch.testing.assert_close(result,torch.full_like(result,old))
    if cuda:
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result=call()
        ids[..., 0].fill_(3)
        graph.replay()
        torch.cuda.synchronize()
    else:
        ids[..., 0].fill_(3)
        result=call()
    torch.testing.assert_close(result,torch.full_like(result,new))
    return dict(model=model,device=device,installed_consumer=installed,operator_graph_replay=cuda,changed_physical_ids=True,
                full_model_pd_tested=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--installed-manifest",type=Path,help="verify and execute loaded vLLM modules on SM80")
    args=parser.parse_args()
    if args.installed_manifest:
        if args.device!="cuda":
            parser.error("installed worker consumers require --device cuda")
        print(json.dumps(verify_loaded(args.installed_manifest),indent=2))
    print(json.dumps([run(model,args.device,args.installed_manifest is not None) for model in ("glm51","v4")],indent=2))
