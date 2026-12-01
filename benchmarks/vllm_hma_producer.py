"""MiniMax r29 V2 prefill capture on the first real decode call, resident-source profile."""
import argparse
from functools import wraps
import json
import os
from pathlib import Path
import re
from benchmarks.vllm_hma_ssd import registered_view

from benchmarks.vllm_hma_geometry import live, registered_tensor
from benchmarks.vllm_hma_ssd import Identity, NativeRows, capture, digest


R29 = {
    "models/minimax_m3/nvidia/model.py": "f8a3cdf42cad1db86030b5b2fa9478d412e11fe15e75f1800fa1d1ad57c69976",
    "models/minimax_m3/common/indexer.py": "bf9315fa2fb655bebc2ce162f35f83f62d3bf1e5b32dd811369f795069b9588b",
    "distributed/kv_transfer/kv_connector/v1/nixl/hisparse.py": "3ced5e27b83ebf6e1bbde4fb5636be226368d1ed8d45a2e3043cb8d8918a93d0",
    "distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py": "76d1d2948c024190024a343d5223e7e150c4cf75f05b9bd626ab37d0020a8c31",
    "distributed/kv_transfer/kv_connector/v1/hisparse/connector.py": "8bb2e0fe678e053505a84af01ed7c1fba0b18f0d5f9d8741424a094880f81e2a",
    "distributed/kv_transfer/kv_connector/v1/hisparse/worker.py": "ea0165566e0a8fb9a923364cfd5edf5685adf3861c19c51d77cfa41e79f3ed1f",
    "v1/core/hisparse_coordinator.py": "f47e9c869f4092867522df3d48a1d00ef5300e79a8a2ff11141625e295f7f94f",
}


def pin_live_engine():
    import importlib.util
    spec = importlib.util.find_spec("vllm")
    if spec is None:
        raise ValueError("r29 vLLM runtime not installed")
    root = Path(spec.origin).parent
    for name,h in R29.items():
        if digest((root/name).read_bytes()) != h:
            raise ValueError("unrecognized r29 runtime source: "+name)

def ids_hash(ids):
    return digest(json.dumps(ids,separators=(",",":")).encode())


def physical_rows(pages, length, size, per_logical, capacity):
    count = (length + size - 1) // size
    if len(pages) < count or len(set(pages[:count])) != count or any(
            not per_logical <= b < capacity for b in pages[:count]):
        raise ValueError("missing, aliased or nonresident logical page")
    return [pages[t // size]*size + t%size for t in range(length)]


def registered_rows(worker, caches, idx, length):
    geom = live(worker)
    groups = worker.kv_cache_config.kv_cache_groups
    tables = worker.block_tables
    rows,layout = {},[]
    for i,g in enumerate(groups):
        kind = type(g.kv_cache_spec).__name__
        role = g.role.value
        if kind == "HiSparseResidentSpec":
            field = "main"
        elif role == "hisparse_indexer":
            field = "index"
        elif role == "hisparse_source" or kind == "HiSparseHotSpec":
            continue
        else:
            raise ValueError(f"unhandled live cache group {i} {kind} {role}")
        size = int(tables.kernel_block_sizes[i])
        count = int(tables.num_blocks.np[i,idx])
        pages = tables.block_tables[i].gpu[idx,:count].tolist()
        for name in g.layer_names:
            match = re.search(r"(?:^|\.)layers\.(\d+)\.",name)
            if not match:
                raise ValueError("unrecognized layer name: "+name)
            key = (field,int(match[1]))
            if key in rows:
                raise ValueError("duplicate layer mapping")
            tensor,width = registered_tensor(caches[name],field,size,geom)
            view = registered_view(tensor,width,field,geom)
            slots = physical_rows(pages,length,size,tables.blocks_per_kv_block[i],tensor.shape[0])
            rows[key] = view,slots
            layout.append((i,key,name,size,width,str(tensor.dtype),list(tensor.shape[1:]),list(tensor.stride())))
    if set(rows) != set(geom.keys()):
        raise ValueError("incomplete native layer set")
    return rows,digest(json.dumps(layout,separators=(",",":")).encode())


def install(module):
    pin_live_engine()
    import torch
    import torch.distributed as dist
    base=Path(os.environ["VLLM_HMA_SSD_CAPTURE"])
    catalog=base/"capture-jobs.json"
    roots=[base/key for key in json.loads(catalog.read_bytes())] if catalog.exists() else [base]
    jobs={}
    for root in roots:
        spec=json.loads((root/"job.json").read_bytes())
        if spec["input_ids_sha256"] in jobs:
            raise ValueError("duplicate sealed input in producer catalog")
        jobs[spec["input_ids_sha256"]] = (root,spec)
    lengths={spec["prompt_tokens"] for _,spec in jobs.values()}
    init=module.init_kv_cache
    execute=module.GPUModelRunner.execute_model
    caches=None
    done=set()
    batch_width=int(os.environ.get("VLLM_HMA_PRODUCER_BATCH","1"))
    rid_keys={}
    trace={} if os.environ.get('VLLM_HMA_TRACE_BOUNDARY')=='1' else None
    pair_trace=None
    if trace is not None and batch_width>1:
        from benchmarks.vllm_p_boundary_probe import PairTrace, install_pair_sampler
        # Distributed initialization occurs inside the worker before the first real execute.
        class LazyTrace:
            def sample(self,*args):
                return pair_trace.sample(*args) if pair_trace is not None else args[0](args[1],args[2])
        install_pair_sampler(module,LazyTrace())
    expected_batches={}
    if batch_width>1:
        keys=list(jobs)
        for begin in range(0,len(keys),batch_width):
            expected_batches[frozenset(keys[begin:begin+batch_width])]=begin

    @wraps(init)
    def register(*a,**kw):
        nonlocal caches
        caches=init(*a,**kw)
        if batch_width>1 and a[2].hisparse_host_num_blocks:
            from benchmarks.vllm_hma_batch_producer import save_pool_geometry
            save_pool_geometry(base, dist.get_rank(), a[2])
        return caches

    @wraps(execute)
    def hooked(worker,scheduler_output,*a,**kw):
        nonlocal pair_trace
        dummy=a[1] if len(a)>1 else kw.get("dummy_run",False)
        profile=a[3] if len(a)>3 else kw.get("is_profile",False)
        if trace is not None and not dummy and not profile:
            from benchmarks.vllm_p_boundary_probe import observe
            if batch_width > 1:
                if pair_trace is None:
                    pair_trace = PairTrace(base, next(iter(jobs)), dist.get_rank())
                pair_trace.before(worker, caches, scheduler_output)
            observe(base/f"boundary-rank-{dist.get_rank()}.private.jsonl",trace,worker,caches,scheduler_output)
        if len(done)<len(jobs) and not dummy and not profile:
            cached=scheduler_output.scheduled_cached_reqs
            for rid,computed in zip(cached.req_ids,cached.num_computed_tokens):
                if (scheduler_output.num_scheduled_tokens.get(rid)!=1 or rid in cached.resumed_req_ids
                        or rid not in worker.req_states.req_id_to_index):
                    continue
                states=worker.req_states
                idx=states.req_id_to_index[rid]
                n=int(states.prompt_len.np[idx])
                if computed != n or int(states.prefill_len.np[idx])!=n or n not in lengths:
                    continue
                key=ids_hash(states.all_token_ids.gpu[idx,:n].tolist())
                if batch_width>1 and key in jobs:
                    rid_keys[rid]=key
                if key not in jobs or key in done:
                    continue
                root,spec=jobs[key]
                tp = spec.get("tp", 8)
                if tp not in (4, 8) or dist.get_world_size()!=tp or Path(worker.vllm_config.model_config.model).resolve()!=Path(spec["model"]):
                    raise ValueError("wrong world size or loaded model")
                torch.cuda.synchronize()
                token=int(states.last_sampled_tokens[idx,0].item())
                try:
                    # V2 post_update writes the same sampled token into all_token_ids.
                    # The decode scheduler has not executed the next forward yet.
                    if int(states.all_token_ids.gpu[idx,n].item()) != token:
                        raise ValueError("last sampled token differs from request history")
                    geom=live(worker)
                    if geom.family=="dsv4":
                        from benchmarks import vllm_dsv4_pd as v4
                        rows,_,layout=v4.native(worker,caches,n,idx=idx)
                        save=v4.capture
                    else:
                        rows,layout=registered_rows(worker,caches,idx,n)
                        save=capture
                    identity=Identity(spec["checkpoint_sha256"],spec["tokenizer_sha256"],layout,
                                      spec["input_ids_sha256"],n,token,tp)
                    if geom.family == "glm51" and os.environ.get("VLLM_GLM_PD_INDEXER"):
                        from benchmarks.vllm_glm_indexer_sm80 import evidence
                        (root/f"indexer-rank-{dist.get_rank()}.sha256").write_text(evidence())
                    save(root,identity,dist.get_rank(),rows,geom)
                    vote=(None,layout,token,n,spec["input_ids_sha256"])
                except Exception as error:
                    vote=(f"rank {dist.get_rank()}: {type(error).__name__}: {error}",)
                votes=[None]*tp
                dist.all_gather_object(votes,vote)
                errors=[v[0] for v in votes if v[0] is not None]
                if errors:
                    raise RuntimeError("SSD capture failed: "+"; ".join(errors))
                if any(v!=votes[0] for v in votes):
                    raise ValueError("rank boundary or native layout mismatch")
                if dist.get_rank()==0:
                    with (root/"complete.json").open("x") as f:
                        json.dump(dict(tp=tp,rank_regions=len(rows),first_token=token,input_sha256=spec["input_ids_sha256"]),f)
                done.add(key)
        result=execute(worker,scheduler_output,*a,**kw)
        if expected_batches and not dummy and not profile:
            counts=scheduler_output.num_scheduled_tokens
            keys=frozenset(rid_keys.get(rid) for rid in counts)
            if len(keys)==len(counts) and keys in expected_batches and all(n==1 for n in counts.values()):
                begin=expected_batches.pop(keys)
                path=base/f"batch-{begin}-native-rank-{dist.get_rank()}.json"
                path.write_text(json.dumps(dict(actual_B=len(counts),input_hashes=sorted(keys))))
        return result

    module.init_kv_cache=register
    module.GPUModelRunner.execute_model=hooked


def producer_command(argv, model, tp=8):
    from benchmarks.pressure_service import set_option
    cmd = list(argv)
    if any(arg.split("=")[0] in ("--kv-transfer-config", "--enable-prefix-caching") for arg in cmd):
        raise ValueError("producer requires native HMA and disabled prefix caching")
    if "serve" in cmd and cmd.index("serve")+1 < len(cmd) and not cmd[cmd.index("serve")+1].startswith("-"):
        cmd[cmd.index("serve")+1] = str(model)
    else:
        set_option(cmd, ["--model"], str(model))
    set_option(cmd, ["--tensor-parallel-size", "--tp-size"], str(tp))
    set_option(cmd, ["--max-num-seqs"], "1")
    if "--no-enable-prefix-caching" not in cmd:
        cmd.append("--no-enable-prefix-caching")
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("model","argv","input-ids","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--checkpoint-sha256",required=True,help="attested exact checkpoint/weights manifest digest")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args()
    ids=json.loads(a.input_ids.read_bytes())
    cmd=json.loads(a.argv.read_bytes())
    if not ids or not all(type(t)is int and t>=0 for t in ids) or not re.fullmatch("[0-9a-f]{64}",a.checkpoint_sha256):
        p.error("invalid input IDs or checkpoint identity")
    if not isinstance(cmd,list) or not cmd or not all(isinstance(x,str) for x in cmd):
        p.error("expected native r29 executable argv array")
    model = a.model.resolve(strict=True)
    cmd = producer_command(cmd, model)
    a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    job=dict(model=str(a.model.resolve(strict=True)),input_ids_sha256=ids_hash(ids),prompt_tokens=len(ids),
             tokenizer_sha256=digest((a.model/"tokenizer.json").read_bytes()),checkpoint_sha256=a.checkpoint_sha256)
    (a.out/"launch.json").write_text(json.dumps(cmd))
    (a.out/"job.json").write_text(json.dumps(job))
    repo=Path(__file__).resolve().parents[1]
    env=dict(os.environ,VLLM_USE_V2_MODEL_RUNNER="1",VLLM_HMA_SSD_CAPTURE=str(a.out.resolve()))
    env.pop("VLLM_HMA_SSD_RESTORE", None)
    env.pop("VLLM_HMA_SSD_D_OUT", None)
    env["PYTHONPATH"]=os.pathsep.join([str(repo/"benchmarks/vllm_pd_probe"),str(repo),env.get("PYTHONPATH","")])
    if a.execute:
        os.execvpe(cmd[0],cmd,env)


if __name__=="__main__":
    main()
