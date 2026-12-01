"""Run one r29 native TP8 producer for an ordered set of real text requests."""
import argparse
import json
import os
from pathlib import Path
import sys
from urllib.request import Request,urlopen

from benchmarks.vllm_hma_producer import ids_hash,producer_command
from benchmarks.vllm_hma_ssd import digest
from benchmarks.vllm_hma_completed import progress, publish
from benchmarks.vllm_hma_geometry import from_model


def prepare(base,workload,model,manifest,tp=8):
    entries=[]
    jobs=[]
    tokenizer=digest((model/"tokenizer.json").read_bytes())
    checkpoint=digest(manifest.read_bytes())
    with workload.open(encoding="utf8") as source:
        for line in source:
            row=json.loads(line)
            ids=row["input_ids"]
            if not ids or any(type(t)is not int or t<0 for t in ids):
                raise ValueError("invalid sealed input IDs")
            key=ids_hash(ids)
            if key in jobs:
                raise ValueError("duplicate input in capture cohort")
            jobs.append(key)
            root=base/key
            root.mkdir(mode=0o700)
            inp=root/"input-ids.json"
            inp.write_text(json.dumps(ids,separators=(",",":")))
            job=dict(model=str(model),tp=tp,input_ids_sha256=key,prompt_tokens=len(ids),
                     tokenizer_sha256=tokenizer,checkpoint_sha256=checkpoint)
            (root/"job.json").write_text(json.dumps(job))
            entries.append(dict(capture=str(root),input_ids=str(inp),reference=str(root/"reference.json")))
    if not entries:
        raise ValueError("capture requires at least one real request")
    (base/"capture-jobs.json").write_text(json.dumps(jobs))
    (base/"planned-cohort.json").write_text(json.dumps(entries))
    return entries


def budget_for(policy, tokens):
    if policy=="fixed-512":
        if tokens not in (None,512): raise ValueError("fixed-512 requires 512 real D outputs")
        return 512
    budget=8 if tokens is None else tokens
    if budget<2: raise ValueError("need at least two P tokens for the capture hook")
    return budget


def save_pool_geometry(base,rank,cfg):
    groups = []
    for group in cfg.kv_cache_groups:
        spec = group.kv_cache_spec
        role = group.role.value
        if type(spec).__name__ == "HiSparseHotSpec":
            continue  # Native scheduler reserves hot pages only after transitioning to host-backed.
        pool = ("host" if role == "hisparse_source" else "gpu" if
                role == "hisparse_indexer" or type(spec).__name__ == "HiSparseResidentSpec" else None)
        if pool is None or spec.block_size <= 0:
            raise ValueError("unknown MiniMax P allocation group")
        groups.append((pool, spec.block_size))
    strides = {t.block_stride for t in cfg.kv_cache_tensors if not t.host_resident}
    if len(strides) != 1 or not cfg.hisparse_host_num_blocks:
        raise ValueError("unknown native P allocation geometry")
    data = dict(groups=groups, gpu_blocks=cfg.num_blocks, gpu_stride=strides.pop(),
                host_blocks=cfg.hisparse_host_num_blocks, host_stride=cfg.hisparse_host_block_stride)
    (base/f"p-capacity-rank-{rank}.json").write_text(json.dumps(data))


def check_capacity(base, lengths, budget, tp):
    plans = [json.loads((base/f"p-capacity-rank-{rank}.json").read_bytes()) for rank in range(tp)]
    if any(plan != plans[0] for plan in plans):
        raise ValueError("unequal native P pool geometry across ranks")
    p = plans[0]
    result = {}
    for pool in ("gpu", "host"):
        sizes = [size for name, size in p["groups"] if name == pool]
        if not sizes:
            raise ValueError("missing full-resident allocation group")
        blocks = 1 + sum((n + budget + size - 1)//size for n in lengths for size in sizes)
        result[pool] = dict(required_blocks=blocks, available_blocks=p[pool+"_blocks"],
                            required_bytes=blocks*p[pool+"_stride"], stride=p[pool+"_stride"])
        if blocks > p[pool+"_blocks"]:
            raise ValueError(f"P batch cannot stay fully resident: {pool} {blocks} > {p[pool+'_blocks']} pages")
    return result


def completions(url,model,ids,budget,policy):
    request=dict(model=model,prompt=ids,temperature=0,max_tokens=budget,ignore_eos=policy=="fixed-512",
                 return_token_ids=True)
    with urlopen(Request(url.rstrip("/")+"/v1/completions",json.dumps(request).encode(),
                         {"Content-Type":"application/json"}),timeout=3600) as response:
        choices=json.load(response)["choices"]
    count=len(ids) if isinstance(ids[0],list) else 1
    if count==1 and len(choices)==1:
        return [check_choice(choices[0],budget,policy)]
    if len(choices)!=count or {c["index"] for c in choices}!=set(range(count)):
        raise ValueError("incomplete native batch response")
    ordered=sorted(choices,key=lambda c:c["index"])
    for prompt,choice in zip(ids,ordered):
        if choice.get("prompt_token_ids")!=prompt:
            raise ValueError("native response prompt IDs differ from submitted choice index")
    return [check_choice(c,budget,policy) for c in ordered]


def complete(url,model,ids,budget,policy):
    return completions(url,model,ids,budget,policy)[0]


def check_choice(choice,budget,policy):
    tokens,finish=choice["token_ids"],choice["finish_reason"]
    if (finish not in ("stop","length") or not isinstance(tokens,list) or len(tokens)>budget
            or any(type(t)!=int for t in tokens)):
        raise ValueError("invalid native completion")
    if policy=="fixed-512" and (budget not in (512,513) or finish!="length" or len(tokens)!=budget):
        raise ValueError("incomplete fixed-512 response")
    return tokens,finish


def drive(base,url,model,budget,policy="natural",reference_mode=None,cross_check_first=None,*,allow_output_differences=False):
    launch=json.loads((base/"launch.json").read_bytes())
    if (launch["reference_budget"],launch.get("output_policy","natural"))!=(budget,policy):
        raise ValueError("output policy differs from the producer launch plan")
    mode=launch.get("reference_mode","dual-prefix")
    check_first=launch.get("cross_check_first",False)
    check_method=launch.get("cross_check_method","boundary-prefill")
    if reference_mode is not None and reference_mode!=mode or cross_check_first is not None and cross_check_first!=check_first:
        raise ValueError("reference options differ from producer plan")
    allow_output_differences=allow_output_differences or launch.get("allow_output_differences",False)
    single=mode=="native-continuation"
    if single and policy!="fixed-512":
        raise ValueError("native-continuation requires fixed-512")
    entries=json.loads((base/"planned-cohort.json").read_bytes())
    if not entries:
        raise ValueError("empty planned capture cohort")
    prefix_path=base/"completed-cohort.json"
    published=json.loads(prefix_path.read_bytes()) if prefix_path.exists() else []
    if published!=entries[:len(published)]:
        raise ValueError("completed requests differ from the launch plan")
    width=launch.get("producer_batch_size",1)
    replies={}
    repeated_first=None
    for i,e in enumerate(entries):
        reference_path=Path(e["reference"])
        if i<len(published) or reference_path.exists():
            sealed=json.loads(reference_path.read_bytes())
            ids=json.loads(Path(e["input_ids"]).read_bytes())
            key=ids_hash(ids)
            if sealed["input_ids_sha256"]!=key or sealed["budget"]!=budget or sealed["reference_mode"]!=mode:
                raise ValueError("stored reference differs from the current plan")
            if sealed.get("auxiliary_check",{}).get("passed") is False and not allow_output_differences:
                raise ValueError("stored native auxiliary control differs")
            if not sealed.get("terminal_at_boundary"):
                root=Path(e["capture"])
                proof=json.loads((root/"complete.json").read_bytes())
                if (proof["input_sha256"]!=key or proof["first_token"]!=sealed["boundary_token"]
                        or sealed["rank_receipt_sha256"]!=[digest((root/f"rank-{r}/receipt.json").read_bytes()) for r in range(proof["tp"])]):
                    raise ValueError("stored rank receipts differ from certified reference")
            if i>=len(published) or i+1==len(entries) and not (base/"cohort.json").exists():
                progress(base,entries,i+1)
            continue
        if i not in replies and (base/"STOP_AFTER_CURRENT").exists():
            return
        root=Path(e["capture"])
        tp=json.loads((root/"job.json").read_bytes()).get("tp",8)
        geom=from_model(json.loads((root/"job.json").read_bytes())["model"])
        keys={f"{field}-{layer}" for field,layer in geom.keys()}
        ids=json.loads(Path(e["input_ids"]).read_bytes())
        if width>1 and i not in replies:
            # Replay the whole planned group after an interrupted publication. This
            # preserves original neighbors for independent same-batch verification.
            begin=i//width*width
            group=entries[begin:begin+width]
            batch=[json.loads(Path(row["input_ids"]).read_bytes()) for row in group]
            plan=check_capacity(base,[len(v) for v in batch],budget+1,tp)
            (base/f"batch-{begin}-capacity.json").write_text(json.dumps(plan))
            answers=completions(url,model,batch,budget+1,policy)
            publish(base/f"batch-{begin}-original-output.private.json",
                    dict(outputs=answers),replace=True)
            expected=dict(actual_B=len(batch),input_hashes=sorted(ids_hash(ids) for ids in batch))
            for rank in range(tp):
                path=base/f"batch-{begin}-native-rank-{rank}.json"
                if not path.exists() or json.loads(path.read_bytes())!=expected:
                    raise ValueError(f"rank {rank} lacks an actual full P continuation batch")
            replies.update((begin+j,answer) for j,answer in enumerate(answers) if begin+j>=i)
            if i==0 and check_first:
                controls=completions(url,model,batch,budget+1,policy)
                comparison=dict(original_outputs=answers,repeated_outputs=controls,prompt_hashes=[ids_hash(v) for v in batch],
                                original_output_hashes=[ids_hash(v) for v,_ in answers],
                                repeated_output_hashes=[ids_hash(v) for v,_ in controls],
                                original_boundary=[v[0] for v,_ in answers],
                                repeated_boundary=[v[0] for v,_ in controls],
                                matched_prefix=[[next((k for k,(x,y) in enumerate(zip(left,right)) if x!=y),
                                                      min(len(left),len(right))) for right,_ in controls]
                                                for left,_ in answers])
                publish(base/f"batch-{begin}-original-control.private.json",comparison,replace=True)
                repeated_first=controls[0]
        tokens,finish=(replies.pop(i) if width>1 else complete(url,model,ids,budget+int(single),policy))
        publish(root/"native-original-output.private.json",dict(tokens=tokens,finish=finish),replace=True)
        key=ids_hash(ids)
        reference=dict(input_ids_sha256=key,budget=budget,output_policy=policy,ignore_eos=policy=="fixed-512",
                       producer_finish=finish,producer_tokens=tokens,prompt_tokens=len(ids),
                       reference_mode=mode,boundary_cross_checked=False)
        if len(tokens)<=1 and finish=="stop" and policy=="natural":
            reference.update(tokens=tokens,terminal_at_boundary=True,decode_tokens=[],finish_reason="stop")
            publish(Path(e["reference"]),reference)
            progress(base,entries,i+1)
            continue
        if not tokens: raise ValueError("no P boundary token")
        proof=json.loads((root/"complete.json").read_bytes())
        key=ids_hash(ids)
        if (proof["tp"],proof["rank_regions"],proof["first_token"],proof["input_sha256"])!=(tp,len(keys),tokens[0],key):
            raise ValueError("producer completion does not bind the HTTP reference")
        first=None
        for rank in range(tp):
            receipt=json.loads((root/f"rank-{rank}/receipt.json").read_bytes())
            identity=receipt["identity"]
            if (receipt["rank"]!=rank or set(receipt["regions"])!=keys or identity["input_ids_sha256"]!=key
                    or identity["first_token"]!=tokens[0] or identity["tp"]!=tp or identity["prompt_tokens"]!=len(ids)
                    or first is not None and first!=identity):
                raise ValueError("mismatched rank or layout in private export")
            first=identity
        # D receives the first P token as input. Generate a separate native control
        # with exactly that input and the same output budget to validate the last D token too.
        if single:
            if len(tokens)!=513 or finish!="length":
                raise ValueError("native reference requires boundary plus 512 actual D outputs")
            suffix,reason=tokens[1:],finish
        if not single or (i==0 and check_first):
            if single and check_method=="original-prompt":
                repeated,stop=repeated_first if width>1 else complete(url,model,ids,budget+1,policy)
                control=repeated[1:]
                expected,observed=tokens,repeated
            else:
                control,stop=complete(url,model,ids+[tokens[0]],budget,policy)
                expected,observed=tokens[1:],control[:len(tokens)-1]
            mismatch=expected!=observed
            matched_prefix=next((j for j,(a,b) in enumerate(zip(expected,observed)) if a!=b),
                                min(len(expected),len(observed)))
            control_output=repeated if single and check_method=="original-prompt" else control
            publish(root/"native-auxiliary-output.private.json",
                    dict(method=check_method,tokens=control_output,finish=stop),replace=True)
            if mismatch:
                publish(root/"native-reference-mismatch.private.json",
                        dict(method=check_method,matched_prefix=matched_prefix,expected=expected,observed=observed),
                        replace=True)
                if not (single and allow_output_differences):
                    raise ValueError(f"native {check_method} reference first differs at zero-based position {matched_prefix}")
            if single:
                reference["auxiliary_check"]=dict(method=check_method,passed=not mismatch,
                                                  first_differing_ordinal=matched_prefix+1 if mismatch else None)
            else:
                suffix,reason=control,stop
            reference["boundary_cross_checked"]=not mismatch and (not single or check_method=="boundary-prefill")
            reference["original_prompt_repeated"]=single and check_method=="original-prompt" and not mismatch
        reference.update(tokens=[tokens[0],*suffix],boundary_token=tokens[0],decode_tokens=suffix,
                         finish_reason=reason,terminal_at_boundary=False,
                         rank_receipt_sha256=[digest((root/f"rank-{rank}/receipt.json").read_bytes()) for rank in range(tp)])
        publish(Path(e["reference"]),reference)
        progress(base,entries,i+1)



def configure_p(cmd,required,width=1):
    from benchmarks.pressure_service import graph_options,pop_option,set_option
    existing=pop_option(cmd,{"--max-model-len"})
    if existing is not None and existing not in ("auto","-1") and int(existing)<required:
        raise ValueError("inherited max-model-len is below real prompt plus native continuation")
    set_option(cmd,["--max-model-len"],str(required))
    set_option(cmd,["--max-num-seqs"],str(width))
    graph_options(cmd,"vllm",width)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["launch","capture"])
    p.add_argument("--out",type=Path,required=True)
    for s in ("model","argv","workload","weights-manifest"): p.add_argument("--"+s,type=Path)
    p.add_argument("--producer-batch-size",type=int,choices=(1,2,4),default=None)
    p.add_argument("--tp",type=int,choices=(4,8),default=8)
    p.add_argument("--reference-mode",choices=("dual-prefix","native-continuation"))
    p.add_argument("--cross-check-first",action="store_true",default=None)
    p.add_argument("--cross-check-method",choices=("boundary-prefill","original-prompt"),
                   default="boundary-prefill",help="independent native correctness control on the first request")
    p.add_argument("--allow-output-differences",action="store_true",help="preserve the native-continuation reference if its auxiliary control differs")
    p.add_argument("--served-model")
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--tokens",type=int)
    p.add_argument("--output-policy",choices=("natural","fixed-512"),default="natural")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    a.tokens=budget_for(a.output_policy,a.tokens)
    os.umask(0o077)
    base=a.out.resolve()
    if a.action=="capture":
        if not a.served_model or a.tokens<2: p.error("supply alias and at least two requested outputs")
        if a.producer_batch_size is not None and json.loads((base/"launch.json").read_bytes()).get("producer_batch_size",1)!=a.producer_batch_size:
            p.error("producer batch size differs from launch")
        drive(base,a.url,a.served_model,a.tokens,a.output_policy,a.reference_mode,a.cross_check_first,
              allow_output_differences=a.allow_output_differences)
        return
    if not all((a.model,a.argv,a.workload,a.weights_manifest)):
        p.error("supply the model, original argv, sealed JSONL workload and actual weights manifest")
    mode=a.reference_mode or "dual-prefix"
    width=a.producer_batch_size or 1
    if width>1 and (a.tp!=4 or mode!="native-continuation"
                    or a.cross_check_first and a.cross_check_method!="original-prompt"):
        p.error("B2/B4 requires TP4 native-continuation and original-prompt for independent checks")
    if a.cross_check_method=="original-prompt" and (not a.cross_check_first or mode!="native-continuation"):
        p.error("original-prompt repetition requires --reference-mode native-continuation --cross-check-first")
    if mode=="native-continuation" and a.output_policy!="fixed-512":
        p.error("--reference-mode native-continuation requires fixed-512")
    base.mkdir(mode=0o700,parents=True,exist_ok=False)
    model=a.model.resolve(strict=True)
    if from_model(model).family=="dsv4":
        if a.execute:
            import importlib.util
            from benchmarks.vllm_dsv4_pd import check_source
            check_source(Path(importlib.util.find_spec("vllm").origin).parent)
    if from_model(model).family=="glm51":
        import importlib.util
        from benchmarks.vllm_hma_geometry import preflight,pin_glm_sources
        result=preflight(model)
        if a.execute:
            pin_glm_sources(Path(importlib.util.find_spec("vllm").origin).parent)
        (base/"glm51-preflight.json").write_text(json.dumps(result))
    if a.tp==4 and from_model(model).family=="minimax":
        from benchmarks.vllm_minimax_repack import check_model, pin_source
        sizing=check_model(model)
        (base/"tp4-model-preflight.json").write_text(json.dumps(sizing))
        if a.execute:
            import importlib.util
            pin_source(Path(importlib.util.find_spec("vllm").origin).parent)
    entries=prepare(base,a.workload,model,a.weights_manifest,a.tp)
    cmd=producer_command(json.loads(a.argv.read_bytes()),model,a.tp)
    required=max(json.loads((Path(e["capture"])/"job.json").read_bytes())["prompt_tokens"] for e in entries)+1+a.tokens
    configure_p(cmd,required,width)
    (base/"launch.json").write_text(json.dumps(dict(command=cmd,producer_batch_size=width,reference_budget=a.tokens,output_policy=a.output_policy,reference_mode=mode,cross_check_first=bool(a.cross_check_first),cross_check_method=a.cross_check_method,allow_output_differences=a.allow_output_differences)))
    repo=Path(__file__).resolve().parents[1]
    env=dict(os.environ,VLLM_USE_V2_MODEL_RUNNER="1",VLLM_HMA_SSD_CAPTURE=str(base))
    if from_model(model).family == "glm51":
        env["VLLM_GLM_PD_INDEXER"] = "sm80-tail-v1"
    else:
        env.pop("VLLM_GLM_PD_INDEXER", None)
    env.pop("VLLM_HMA_PRODUCER_BATCH",None)
    if width>1:
        env["VLLM_HMA_PRODUCER_BATCH"]=str(width)
    for k in ("VLLM_HMA_SSD_RESTORE","VLLM_HMA_SSD_D_OUT","VLLM_HMA_SSD_WAVE"):
        env.pop(k,None)
    env["PYTHONPATH"]=os.pathsep.join([str(repo/"benchmarks/vllm_pd_probe"),str(repo),env.get("PYTHONPATH","")])
    if a.execute:
        os.execvpe(cmd[0],cmd,env)


if __name__=="__main__": main()
