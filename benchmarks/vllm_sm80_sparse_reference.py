"""Opt-in PyTorch numerical consumers at the native fork's physical-row boundary.

Qualify eagerly before any graph or service run. Leaves cache writes, HMA selection,
compression, prefill, index selection and scheduler ownership with the engine.
"""
from hashlib import sha256
import ast
from pathlib import Path
import torch


def _reduce(q, rows, valid, scale, value_dim, sink=None):
    rows = rows.float().masked_fill(~valid.unsqueeze(-1), 0)
    scores = torch.einsum("bhd,bkd->bhk", q.float(), rows)*scale
    scores = scores.masked_fill(~valid[:,None,:], -torch.inf)
    if sink is not None:
        scores = torch.cat((scores,sink.float().reshape(1,-1,1).expand(q.size(0),-1,-1)),dim=-1)
    weights = torch.softmax(scores,dim=-1).nan_to_num()[...,:rows.size(1)]
    return torch.einsum("bhk,bkd->bhd",weights,rows[:,:,:value_dim]).to(q.dtype)


def selected_slots(ids, lengths, *, resolved_counts=False):
    """Native FlashMLA lengths bound a prefix; HMA counts valid IDs in place."""
    valid=ids>=0
    if lengths is None:
        return valid
    if resolved_counts:
        return valid & (valid.cumsum(-1)<=lengths.reshape(-1,1))
    return valid & (torch.arange(ids.size(-1),device=ids.device)<lengths.reshape(-1,1))


def glm51_bf16(self,q,kv_c_and_k_pe_cache,topk_indices,topk_length=None,actual_num_heads=None, *, resolved_counts=False):
    if self.need_to_return_lse_for_decode or q.dtype!=torch.bfloat16 or kv_c_and_k_pe_cache.dtype!=q.dtype:
        raise ValueError("requires BF16 MLA and single decode context shard")
    if q.shape[-1]!=576 or kv_c_and_k_pe_cache.shape[-1]!=576:
        raise ValueError("expected GLM MLA 512+64")
    cache=kv_c_and_k_pe_cache.view(-1,576)
    ids=topk_indices.long()
    valid=selected_slots(ids,topk_length,resolved_counts=resolved_counts)&(ids<len(cache))
    return _reduce(q[:,:actual_num_heads],cache[ids.clamp(0,len(cache)-1)],valid,self.softmax_scale,512),None


def glm51_triton(self,q,kv,ids,lengths=None,actual_num_heads=None):
    """Production candidate: split-KV Triton consumer, with native prefix semantics."""
    from vllm.v1.attention.ops.triton_mla_sparse_kernel import triton_mla_sparse_attention
    if self.need_to_return_lse_for_decode or q.dtype!=torch.bfloat16 or kv.dtype!=q.dtype or q.shape[-1]!=576:
        raise ValueError("requires single-shard BF16 sparse MLA 512+64")
    if lengths is not None:
        ids=ids.masked_fill(~selected_slots(ids,lengths),-1)
    indices=ids.view(ids.size(0),1,-1)
    return triton_mla_sparse_attention(q[:,:actual_num_heads],kv.view(-1,1,576),indices,self.softmax_scale),None


def _v4_rows(cache,ids,lens,resolved_counts=False):
    if cache.ndim!=4 or cache.dtype!=torch.uint8 or cache.shape[2:]!=(1,584):
        raise ValueError("expected packed OCP V4 [pages,block,1,584] cache")
    n,b=cache.shape[:2]
    page=cache.view(n,b*584)
    ids=ids.view(ids.size(0),-1).long()
    valid=selected_slots(ids,lens,resolved_counts=resolved_counts)&(ids<n*b)
    safe=ids.clamp(0,n*b-1)
    addr=(safe%b)[:,:,None]
    p=(safe//b)[:,:,None]
    raw=page[p,addr*576+torch.arange(576,device=ids.device)]
    encoded=page[p,576*b+addr*8+torch.arange(7,device=ids.device)]
    # Decode E4M3FN bytes with ordinary FP32 ops, including subnormals, on SM80.
    x=raw[...,:448].to(torch.int32)
    exp=(x>>3)&15
    mant=x&7
    val=torch.where(exp==0,mant.float()/512,(1+mant.float()/8)*torch.exp2(exp.float()-7))
    val=val.masked_fill((exp==15)&(mant==7),float("nan"))
    val=torch.where((x&128)!=0,-val,val)*torch.exp2(encoded.float()-127).repeat_interleave(64,dim=-1)
    rope=raw[...,448:].contiguous().view(torch.bfloat16).float()
    return torch.cat((val.to(torch.bfloat16).float(),rope),dim=-1),valid


def v4_decode(*,q,k_cache,block_table,head_dim_v,tile_scheduler_metadata,cache_seqlens,
              is_fp8_kvcache,indices,topk_length,softmax_scale,attn_sink,extra_k_cache,
              extra_indices_in_kvcache,extra_topk_length,out,extra_resolved_counts=False):
    if block_table is not None or cache_seqlens is not None or head_dim_v!=512 or not is_fp8_kvcache or q.size(1)!=1:
        raise ValueError("expected one query with resolved physical indices")
    rows,valid=_v4_rows(k_cache,indices,topk_length)
    if extra_k_cache is not None:
        extra,mask=_v4_rows(extra_k_cache,extra_indices_in_kvcache,extra_topk_length,extra_resolved_counts)
        rows,valid=torch.cat((rows,extra),1),torch.cat((valid,mask),1)
    out.copy_(_reduce(q[:,0],rows,valid,softmax_scale,512,attn_sink).unsqueeze(1))
    return out,None


PINS={
    "glm51":("vllm.v1.attention.backends.mla.flashmla_sparse","7ecdfef953fdb2d0867b6e958c2b2d287d70f5b390ce18156dd54cdd84485a38"),
    "v4":("vllm.models.deepseek_v4.nvidia.flashmla","ca73e2417f0210ac4fe74cbd6e574174d3a1ff30aed0b9156ee479cbfd642ee2"),
}


def patched_source(model, data, *, candidate=True):
    """Keep r29 metadata, HMA resolve/write/mirror, and model registration intact."""
    if sha256(data).hexdigest()!=PINS[model][1]:
        raise ValueError("unverified vLLM consumer source")
    source=data.decode()
    lines=source.splitlines(keepends=True)
    tree=ast.parse(source)
    if model=="v4":
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DeepseekV4FlashMLAAttention")
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_forward_decode")
        branch=next(n for n in method.body if isinstance(n,ast.If) and
                    ast.unparse(n.test)=="current_platform.get_device_capability().major == 8")
        if candidate:
            # Preserve r29 gather, score/value matmuls, BF16 rounding and sink.
            # Each selected set has its own validity descriptor.
            call=next(n for n in branch.body if isinstance(n,ast.Expr) and
                      isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=="_dense_sparse_mla_attention")
            lines[call.lineno-1:call.lineno-1]=[
                "            from benchmarks.vllm_sm80_sparse_reference import selected_slots\n",
                "            swa_ids = swa_indices.reshape(num_decode_tokens,-1)\n",
                "            valid_slots = selected_slots(swa_ids,swa_lens)\n",
                "            if not swa_only:\n",
                "                extra_ids = topk_indices.reshape(num_decode_tokens,-1)\n",
                "                valid_slots = torch.cat((valid_slots, selected_slots(extra_ids,topk_lens, resolved_counts=self.hisparse_cache is not None)),dim=1)\n"]
            # Add the optional keyword only to the decode call. Prefill keeps its existing bound.
            assembled="".join(lines).replace("                gathered_lens,\n                self.scale,\n                self.attn_sink,\n                output,",
                    "                gathered_lens,\n                self.scale,\n                self.attn_sink,\n                output, valid_slots=valid_slots,")
            # Do not dereference stale positive padding before the visibility mask.
            assembled=assembled.replace(
                "                swa_indices,\n                swa_metadata.block_size,",
                "                swa_indices.masked_fill(~selected_slots(swa_indices.reshape(num_decode_tokens,-1),swa_lens).view_as(swa_indices),0),\n                swa_metadata.block_size,")
            assembled=assembled.replace(
                "                    topk_indices[:, 0, :],\n                    block_size,",
                "                    topk_indices[:,0,:].masked_fill(~selected_slots(topk_indices[:,0,:],topk_lens,resolved_counts=self.hisparse_cache is not None),0),\n                    block_size,")
            assembled=assembled.replace(
                "            assert swa_indices is not None and swa_lens is not None",
                "            from benchmarks.vllm_sm80_sparse_reference import selected_slots\n            assert swa_indices is not None and swa_lens is not None",1)
            start=assembled.index("def _dense_sparse_mla_attention(")
            end=assembled.index("def _dequantize_indexed_k_rows(",start)
            fn=assembled[start:end].replace("    out: torch.Tensor,","    out: torch.Tensor,\n    valid_slots: torch.Tensor | None = None,")
            fn=fn.replace("    scores = torch.matmul(q,", "    if valid_slots is not None:\n        kv = kv.masked_fill(~valid_slots[:,:,None],0)\n    scores = torch.matmul(q,")
            fn=fn.replace("positions[None, None, :] >= topk_length[:, None, None]", "(positions[None, None, :] >= topk_length[:, None, None]) if valid_slots is None else ~valid_slots[:,None,:]")
            lines=[assembled[:start]+fn+assembled[end:]]
        else:
            # Use the native call arguments, after swap_in and physical_kv_cache, but
            # choose the explicit SM80 numerical consumer instead of the FlashMLA kernel.
            call=ast.get_source_segment(source,branch.orelse[0]).replace("flash_mla_with_kvcache(", "v4_decode(",1)
            call=call.replace("out=output.unsqueeze(1),","out=output.unsqueeze(1), extra_resolved_counts=self.hisparse_cache is not None,")
            lines[branch.body[0].lineno-1:branch.body[-1].end_lineno]=[
                "            from benchmarks.vllm_sm80_sparse_reference import v4_decode\n",
                "            "+call+"\n"]
    else:
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="FlashMLASparseImpl")
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_bf16_flash_mla_kernel")
        consumer="glm51_triton" if candidate else "glm51_bf16"
        lines[method.body[0].lineno-1:method.body[0].lineno-1]=[
            "        if current_platform.is_device_capability(80):\n",
            f"            from benchmarks.vllm_sm80_sparse_reference import {consumer}\n",
            f"            return {consumer}(self,q,kv_c_and_k_pe_cache,topk_indices,topk_length,actual_num_heads)\n"]
        # At this call site r29 passes HMA valid counts, not native prefix lengths.
        full="".join(lines)
        # Use the originally resolved positions, masking only values beyond the declared count.
        insert="                decode_out, _ = self._bf16_flash_mla_kernel("
        pos=full.index(insert)
        full=full[:pos]+full[pos:].replace(insert,
            "                if current_platform.is_device_capability(80):\n"
            "                    from benchmarks.vllm_sm80_sparse_reference import selected_slots\n"
            "                    decode_topk = decode_topk.masked_fill(~selected_slots(decode_topk, decode_lengths, resolved_counts=True), -1)\n"
            "                    decode_lengths = None\n"+insert,1)
        lines=full.splitlines(keepends=True)
        init=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="__init__")
        lines[init.body[0].lineno-1:init.body[0].lineno-1]=[
            '        if current_platform.is_device_capability(80) and kv_cache_dtype not in ("auto","bfloat16"):\n',
            '            raise ValueError("SM80 GLM numerical gate requires BF16 MLA KV")\n']
        backend=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="FlashMLASparseBackend")
        supports=next(n for n in backend.body if isinstance(n,ast.FunctionDef) and n.name=="supports_compute_capability")
        lines[supports.body[0].lineno-1:supports.end_lineno]=[
            "        return (capability.major, capability.minor) == (8, 0) or capability.major in [9, 10]\n"]
    generated="".join(lines)
    compile(generated,PINS[model][0],"exec")
    return generated


def artifacts(source_root,candidate):
    prepared={}
    for model,(module,_) in PINS.items():
        path=Path(*module.split(".")[1:]).with_suffix(".py")
        prepared[path]=patched_source(model,(source_root/path).read_bytes(),candidate=candidate).encode()
    if candidate:
        path=Path("v1/attention/ops/triton_mla_sparse_kernel.py")
        kernel=Path(__file__).resolve().parents[1]/"reference/glm-hybrid-sm80/third-party/patches/vllm-pr-38476/files/vllm"/path
        prepared[path]=kernel.read_bytes()
    return prepared


def verify_loaded(manifest):
    """Inspect actual Python module origins and digests inside the container."""
    import importlib
    import json
    report=json.loads(manifest.read_bytes())
    origins={}
    for name,expected in report["modules"].items():
        module=importlib.import_module(name)
        path=Path(module.__file__).resolve()
        if sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"wrong loaded {name} from {path}")
        origins[name]=str(path)
    return dict(mode=report["mode"],origins=origins)


def prepare_overlay(source_root, output_root, candidate=True):
    import json
    prepared=artifacts(source_root,candidate)
    output_root.mkdir(parents=True,exist_ok=False)
    modules={}
    for path,data in prepared.items():
        target=output_root/path
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        modules["vllm."+".".join(path.with_suffix("").parts)]=sha256(data).hexdigest()
    modules["benchmarks.vllm_sm80_sparse_reference"]=sha256(Path(__file__).read_bytes()).hexdigest()
    (output_root/"manifest.json").write_text(json.dumps(dict(mode="candidate" if candidate else "oracle",modules=modules),indent=2))


if __name__=="__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root",type=Path)
    parser.add_argument("--output-root",type=Path)
    parser.add_argument("--oracle",action="store_true")
    parser.add_argument("--verify-loaded",type=Path,metavar="MANIFEST")
    args=parser.parse_args()
    if args.verify_loaded:
        print(json.dumps(verify_loaded(args.verify_loaded),indent=2))
    elif args.vllm_root and args.output_root:
        prepare_overlay(args.vllm_root,args.output_root,not args.oracle)
    else:
        parser.error("supply --verify-loaded or both source and output roots")
