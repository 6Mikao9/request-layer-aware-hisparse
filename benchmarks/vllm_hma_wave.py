"""Launch and qualify one async r29 SSD wave of real requests."""
import argparse
import contextvars
from functools import wraps
import json
import os
from pathlib import Path
from time import perf_counter_ns
from urllib.request import Request,urlopen

from benchmarks.vllm_hma_producer import ids_hash,pin_live_engine
from benchmarks.vllm_hma_ssd import digest
from benchmarks.vllm_native_dispatch import NativeDecodeGraph, SCHEMA as NATIVE_DISPATCH_SCHEMA
from benchmarks.vllm_native_nsight import NativeCaptureWindow, configured_span, dispatch_identity


def pure_decode_ordinal(req_states,progress,counts,bucket,wave_size):
    if len(progress)!=wave_size or bucket!=wave_size or counts!=[1]*wave_size:
        return None
    # The D prompt is the original prefix and the sampled P token; at D step 1
    # only the original prefix (prompt_len - 1) is computed.
    ordinals={int(n)-int(req_states.prompt_len.np[req_states.req_id_to_index[rid]])+2
              for rid,n in progress.items()}
    return ordinals.pop() if len(ordinals)==1 and min(ordinals)>=1 else None


def wave_context_length(wave,budget,fixed=None):
    required=max(entry["length"] for entry in wave)+1+budget
    if fixed is None:
        return required
    if type(fixed) is not int or fixed<required:
        raise ValueError(f"fixed context length must be at least {required} for this prompt and output budget")
    return fixed


class CompactCleanGraph:
    """CPU-only per-rank evidence of actual decode and full graph return."""

    def __init__(self,batch):
        self.batch=batch
        self.startup=0
        self.steps=[]

    def observe(self,req_states,progress,counts,buckets,readbacks):
        ids=set(progress)
        if not self.steps and ids and not ids.intersection(readbacks):
            self.startup+=1
            return False
        if len(readbacks)!=self.batch or ids!=set(readbacks):
            raise ValueError("staged clean decode contains partial or foreign requests")
        ordinal=pure_decode_ordinal(req_states,progress,counts,self.batch,self.batch)
        expected=len(self.steps)+1
        if (expected>512 or ordinal!=expected
                or any(int(progress[rid])-readbacks[rid]+1!=ordinal for rid in ids)):
            raise ValueError("staged clean decode does not advance from each verified boundary")
        if buckets not in ([],[self.batch]):
            raise ValueError("staged clean decode returned an unexpected graph bucket")
        self.steps.append([ordinal,len(ids),bool(buckets)])
        return ordinal==512


def compact_graph_evidence(receipt,rank,batch,warm,intervals):
    rows=receipt["steps"]
    if (receipt["rank"]!=rank or type(receipt["startup_steps_excluded"]) is not int
            or receipt["startup_steps_excluded"]<0 or len(rows)!=512
            or warm<1 or intervals<1 or warm+intervals>512):
        raise ValueError("invalid staged clean graph receipt")
    for ordinal,row in enumerate(rows,1):
        if len(row)!=3 or row[:2]!=[ordinal,batch] or type(row[2]) is not bool:
            raise ValueError("staged clean evidence has malformed ordinal or actual B")
    if not all(row[2] for row in rows[warm:warm+intervals]):
        raise ValueError("staged clean measured window contains a non-full graph step")
    return sum(row[2] for row in rows),sum(row[2] for row in rows[warm:])


def bind_worker(module):
    pin_live_engine()
    from benchmarks import vllm_hma_wave_connector as connector
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    import torch.distributed as dist
    root=Path(os.environ["VLLM_HMA_SSD_D_OUT"])
    active=contextvars.ContextVar("native_ssd_step",default=None)
    original=module.GPUModelRunner.execute_model
    initialize=module.GPUModelRunner.initialize_kv_cache
    @wraps(initialize)
    def bind_and_record(worker,kv_cache_config,is_profiling=False,*args,**kwargs):
        connector.WORKER=worker
        result=initialize(worker,kv_cache_config,is_profiling,*args,**kwargs)
        if not is_profiling:
            cfg=worker.vllm_config
            config=dict(async_scheduling=cfg.scheduler_config.async_scheduling,
                        max_concurrent_batches=cfg.max_concurrent_batches,
                        num_lookahead_tokens=cfg.num_lookahead_tokens,
                        cudagraph_mode=str(cfg.compilation_config.cudagraph_mode))
            rank=dist.get_rank()
            from benchmarks.vllm_kv_storage_audit import write_receipt
            write_receipt(worker,rank,root)
            with (root/f"runtime-{rank}.json").open("x") as f:
                json.dump(dict(rank=rank,config=config),f)
        return result
    module.GPUModelRunner.initialize_kv_cache=bind_and_record
    mode=os.environ.get("VLLM_HMA_WAVE_MODE")
    wave=json.loads(Path(os.environ["VLLM_HMA_SSD_WAVE"]).read_bytes())
    host_audit=swap_audit=None
    audit_host=os.environ.get("VLLM_HMA_POST_ADMISSION_AUDIT","0")!="0"
    audit_swap=os.environ.get("VLLM_HMA_SWAP_PLAN_AUDIT","0")!="0"
    if audit_host or audit_swap:
        from vllm.distributed import get_tp_group
        import torch

        audit_synchronize=torch.cuda.synchronize

        def audit_vote(local_ok):
            group=get_tp_group()
            votes=[None]*group.world_size
            dist.all_gather_object(votes,local_ok,group=group.cpu_group)
            return len(votes)==4 and all(vote is True for vote in votes)

    if audit_host:
        from benchmarks.vllm_hma_post_admission_audit import from_environment as host_from_env
        host_audit=host_from_env(mode,wave,root)
        connector.POST_ADMISSION_AUDIT=host_audit
    if audit_swap:
        from benchmarks.vllm_hma_swap_plan_audit import from_environment as swap_from_env
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import _get_hisparse_cache
        swap_audit=swap_from_env(mode,wave,root)

    native=NativeDecodeGraph(len(wave)) if all(row.get("native_dispatch",False) for row in wave) else None
    native_span=configured_span(mode,native is not None)
    compact=CompactCleanGraph(len(wave)) if native is None and mode=="clean" and all(
        row.get("staged_admission",False) for row in wave) else None
    if mode=="natural" or mode=="clean" and compact is None and native is None:
        return
    full=ModelCudaGraphManager.run_fullgraph
    nsys=(native is None and mode=="profiled" and bool(os.environ.get("HISPARSE_PD_NSYS_RANGE")))
    capture=None
    native_capture=None
    wave_size=len(wave) if nsys else None

    @wraps(full)
    def replay(manager,desc,*a,**kw):
        nonlocal capture
        state=active.get()
        ordinal=None
        if state is not None:
            bucket=int(desc.num_tokens)
            state["buckets"].append(bucket)
            if nsys:
                ordinal=pure_decode_ordinal(connector.WORKER.req_states,state["_native_progress"],
                                            state["counts"],bucket,wave_size)
        if ordinal is not None:
            if capture is None:
                from benchmarks.pd_nsight_window import CaptureWindow
                capture=CaptureWindow.from_env(dist.get_rank())
            with capture.step(ordinal,len(state["_native_progress"])):
                return full(manager,desc,*a,**kw)
        result=full(manager,desc,*a,**kw)
        return result

    @wraps(original)
    def step(worker,scheduler_output,*a,**kw):
        nonlocal native_capture
        connector.WORKER=worker
        dummy=a[1] if len(a)>1 else kw.get("dummy_run",False)
        profile=a[3] if len(a)>3 else kw.get("is_profile",False)
        counts=scheduler_output.num_scheduled_tokens
        if not counts or dummy or profile: return original(worker,scheduler_output,*a,**kw)
        cache=scheduler_output.scheduled_cached_reqs
        progress=dict(zip(cache.req_ids,cache.num_computed_tokens))
        progress.update((r.req_id,r.num_computed_tokens) for r in scheduler_output.scheduled_new_reqs)
        requests={rid:progress[rid] for rid in counts}
        if host_audit is not None and not host_audit.finished:
            host_audit.before_decode(
                requests,counts,connector.WAVE_READBACKS,rank=dist.get_rank(),
                synchronize=lambda:audit_synchronize(worker.device),all_ranks_ok=audit_vote,
            )
        if native is not None:
            state=dict(buckets=[])
            token=active.set(state)
            try:
                identity=(dispatch_identity(native,requests,list(counts.values()),connector.WAVE_READBACKS)
                          if native_span is not None or swap_audit is not None else None)
                if identity is None or native_span is None:
                    result=original(worker,scheduler_output,*a,**kw)
                else:
                    if native_capture is None:
                        import torch
                        native_capture=NativeCaptureWindow(dist.get_rank(),*native_span,torch.cuda)
                    with native_capture.dispatch(*identity):
                        result=original(worker,scheduler_output,*a,**kw)
            finally:
                active.reset(token)
            finished=native.observe(requests,list(counts.values()),state["buckets"],connector.WAVE_READBACKS)
            if swap_audit is not None and identity is not None:
                swap_audit.after_dispatch(
                    identity,state["buckets"],worker,_get_hisparse_cache,rank=dist.get_rank(),
                    synchronize=lambda:audit_synchronize(worker.device),vote=audit_vote,
                )
            if finished:
                rank=dist.get_rank()
                receipt=native.receipt(rank)
                if native_capture is not None:
                    receipt["native_nsys_window"]=native_capture.receipt()
                with (root/f"native-decode-{rank}.json").open("x") as handle:
                    json.dump(receipt,handle)
            return result
        if compact is not None:
            state=dict(buckets=[])
            token=active.set(state)
            try:
                result=original(worker,scheduler_output,*a,**kw)
            finally:
                active.reset(token)
            if compact.observe(worker.req_states,requests,list(counts.values()),state["buckets"],connector.WAVE_READBACKS):
                rank=dist.get_rank()
                with (root/f"clean-decode-{rank}.json").open("x") as handle:
                    json.dump(dict(rank=rank,startup_steps_excluded=compact.startup,steps=compact.steps),handle)
            return result
        # Private receipt stores only request-ID digests and per-request length.
        state=dict(progress={digest(r.encode())[:20]:int(n) for r,n in requests.items()},
                   counts=list(counts.values()),buckets=[])
        if nsys: state["_native_progress"]=requests
        token=active.set(state)
        start=perf_counter_ns()
        try: result=original(worker,scheduler_output,*a,**kw)
        finally: active.reset(token)
        end=perf_counter_ns()
        state.pop("_native_progress",None)
        if mode=="profiled":
            with (root/f"host-forward-{dist.get_rank()}.jsonl").open("a") as f:
                f.write(json.dumps(dict(start_ns=start,return_ns=end,request_count=len(counts),buckets=state["buckets"]))+"\n")
        with (root/f"graph-{dist.get_rank()}.jsonl").open("a") as f: f.write(json.dumps(state)+"\n")
        return result

    module.GPUModelRunner.execute_model=step
    ModelCudaGraphManager.run_fullgraph=replay


def validate_swap_plan_receipts(swap_receipts,tp,batch):
    if not swap_receipts:
        raise ValueError("incomplete swap plan diagnostic receipts")
    if any(row.get("timing_qualified") is not False for row in swap_receipts):
        raise ValueError("incomplete swap plan diagnostic receipts")
    has_numeric=[("indexer_numeric" in row) for row in swap_receipts]
    if any(has_numeric):
        if not all(has_numeric):
            raise ValueError("incomplete swap plan diagnostic receipts")
        by_dispatch={}
        for row in swap_receipts:
            by_dispatch.setdefault(row["dispatch"],[]).append(row)
        if len(by_dispatch)<2:
            raise ValueError("incomplete swap plan diagnostic receipts")
        saw_d1=False
        saw_full_graph=False
        for dispatch,rows in sorted(by_dispatch.items()):
            if sorted(row["rank"] for row in rows)!=list(range(tp)):
                raise ValueError("incomplete swap plan diagnostic receipts")
            if any(row.get("local_ok") is not True or row.get("error_type") is not None
                   or row.get("actual_batch")!=batch or row.get("min_d")!=row.get("max_d")
                   for row in rows):
                raise ValueError("incomplete swap plan diagnostic receipts")
            min_ds={row["min_d"] for row in rows}
            buckets_set={tuple(row.get("graph_buckets",())) for row in rows}
            modes={row["indexer_numeric"].get("execution_mode") for row in rows}
            if len(min_ds)!=1 or len(buckets_set)!=1 or len(modes)!=1:
                raise ValueError("incomplete swap plan diagnostic receipts")
            ordinal=min_ds.pop()
            buckets=buckets_set.pop()
            mode=modes.pop()
            for row in rows:
                num=row["indexer_numeric"]
                if (num.get("schema")!="minimax-indexer-numerics-v2"
                        or num.get("timing_qualified") is not False
                        or num.get("rank")!=row["rank"]
                        or num.get("ordinal")!=ordinal
                        or num.get("actual_batch")!=batch):
                    raise ValueError("incomplete swap plan diagnostic receipts")
                snap_modes=num.get("score_snapshot_modes")
                if not isinstance(snap_modes,dict) or not snap_modes:
                    raise ValueError("incomplete swap plan diagnostic receipts")
                if mode=="full_graph_replay":
                    if (buckets!=(batch,) or num.get("graph_bucket")!=batch
                            or any(v!="graph_capture" for v in snap_modes.values())):
                        raise ValueError("incomplete swap plan diagnostic receipts")
                elif mode=="no_full_graph_replay_observed":
                    if buckets!=() or num.get("graph_bucket") is not None:
                        raise ValueError("incomplete swap plan diagnostic receipts")
                else:
                    raise ValueError("incomplete swap plan diagnostic receipts")
            if ordinal==1:
                saw_d1=True
            if ordinal>1 and mode=="full_graph_replay":
                saw_full_graph=True
        if not (saw_d1 and saw_full_graph):
            raise ValueError("incomplete swap plan diagnostic receipts")
        return "indexer-numeric-v2",[
            dict(
                rank=row["rank"],dispatch=row["dispatch"],min_d=row["min_d"],max_d=row["max_d"],
                actual_batch=row["actual_batch"],graph_buckets=row.get("graph_buckets",[]),
                local_ok=row["local_ok"],error_type=row["error_type"],
                indexer_execution_mode=row["indexer_numeric"]["execution_mode"],
                indexer_graph_bucket=row["indexer_numeric"]["graph_bucket"],
            )
            for row in swap_receipts
        ]
    dispatches={row["dispatch"] for row in swap_receipts}
    if not {96,128}<=dispatches or any(
        sorted(row["rank"] for row in swap_receipts if row["dispatch"]==dispatch)!=list(range(tp))
        for dispatch in dispatches
    ):
        raise ValueError("incomplete swap plan diagnostic receipts")
    return "swap-plan-v1",[
        {field:row[field] for field in ("rank","dispatch","actual_batch","local_ok","error_type")}
        for row in swap_receipts
    ]


def verify(root,wave,*,clean=False,tp=8,warm=32,intervals=256):
    from benchmarks.vllm_native_dispatch import read_rank_graph, validate_dispatch
    wanted={e["sha"]:e for e in wave}
    native=bool(wave[0].get("native_dispatch",False))
    staged_clean=clean and not native and bool(wave[0].get("staged_admission",False))
    if native:
        events=[json.loads(line) for line in (root/"staged-admission.jsonl").read_bytes().splitlines()]
        dispatches,native_evidence=validate_dispatch(events,len(wave))
        native_evidence["ranks"]=[]
        cohort_ordinals={entry["sha"]:i for i,entry in enumerate(wave,1)}
    canon=None
    host_counts=[]
    startup_counts=[]
    decode_counts=[]
    steady_graph_counts=[]
    cache_modes=set()
    placement_canon=None
    native_hisparse=set()
    for rank in range(tp):
        imports=list(root.glob(f"import-*-{rank}.json"))
        readbacks={}
        host_only=0
        placement_paths={}
        for f in imports:
            v=json.loads(f.read_bytes())
            if not v["ok"] or v["rank"]!=rank or v["key"] not in wanted: raise ValueError("import failed")
            if tp==4 and v.get("world_size")!=tp:
                raise ValueError("import lacks the actual TP4 world size")
            e=wanted[v["key"]]
            if v.get("staged_admission",False)!=e.get("staged_admission",False):
                raise ValueError("import receipt differs from staged admission identity")
            placement=e.get("import_placement")
            if placement is not None:
                path=v.get("placement_path")
                enabled=v.get("native_hisparse_enabled")
                if (v.get("import_placement")!=placement or path not in ("native-host","native-resident")
                        or type(enabled) is not bool or enabled!=(v.get("cache_mode")=="hybrid")
                        or path=="native-host" and not enabled
                        or placement=="host-diagnostic" and path!="native-host"
                        or path=="native-resident" and v["host_only_layer_rows"]):
                    raise ValueError("import placement lacks matching native allocation evidence")
                native_hisparse.add(enabled)
                placement_paths[v["key"]]=path
            if (root/"c4-abi.json").exists():
                pinned=json.loads((root/"c4-abi.json").read_bytes())
                required={k:h for k,h in pinned.items() if ".core.hisparse_coordinator" not in k}
                if v.get("c4_abi")!=required or v.get("cache_mode")!="hybrid":
                    raise ValueError("import lacks the complete live C4 Hybrid ABI")
            cache_modes.add(v.get("cache_mode","unrecorded"))
            if len(cache_modes)>1: raise ValueError("mixed receiver cache modes")
            if (v["tokens"],v["first"])!=(e["length"],e["first"]): raise ValueError("different capture")
            if not 0<=v["host_only_layer_rows"]<=e.get("layers",60)*e["length"]:
                raise ValueError("invalid host-only readback row count")
            host_only+=v["host_only_layer_rows"]
            readbacks[f.name.split("-")[1]]=e
        if len(readbacks)!=len(wanted) or {v["sha"] for v in readbacks.values()}!=set(wanted):
            raise ValueError("missing rank or request evidence")
        if placement_canon is None: placement_canon=placement_paths
        elif placement_canon!=placement_paths: raise ValueError("TP ranks disagree on native import placement")
        if native:
            host_counts.append(host_only)
            request_ordinals={rid:cohort_ordinals[row["sha"]] for rid,row in readbacks.items()}
            native_evidence["ranks"].append(read_rank_graph(root,rank,request_ordinals,dispatches))
            continue
        if clean:
            if list(root.glob("graph-*.jsonl")):
                raise ValueError("clean run contains profiled graph hooks")
            host_counts.append(host_only)
            if staged_clean:
                receipt=json.loads((root/f"clean-decode-{rank}.json").read_bytes())
                full,steady=compact_graph_evidence(receipt,rank,len(wave),warm,intervals)
                if canon is None: canon=receipt["steps"]
                elif canon!=receipt["steps"]: raise ValueError("TP compact clean graph evidence differs")
                startup_counts.append(receipt["startup_steps_excluded"])
                decode_counts.append(len(receipt["steps"]))
                steady_graph_counts.append(steady)
            continue
        steps=[json.loads(line) for line in (root/f"graph-{rank}.jsonl").read_bytes().splitlines()]
        host_counts.append(host_only)
        seen=set()
        previous={}
        full=0
        startup=0
        measured=[]
        steady_graph=0
        for step in steps:
            ids=set(step["progress"])
            # r29 may execute its own tiny startup requests before the client
            # wave. They are outside both the imported cohort and its timing.
            if not seen and ids and not ids.intersection(readbacks):
                startup+=1
                continue
            if ids-set(readbacks) or not ids or step["counts"]!=[1]*len(ids):
                raise ValueError("prefill or foreign work entered decode service")
            for rid,progress in step["progress"].items():
                if progress!=previous.get(rid,readbacks[rid]["length"]-1)+1:
                    raise ValueError("request did not advance once from the captured boundary")
                previous[rid]=progress
            seen.update(ids)
            measured.append(step)
            if ids==set(readbacks) and step["buckets"]==[len(ids)]:
                full+=1
                if all(progress-readbacks[rid]["length"]+1>32 for rid,progress in step["progress"].items()):
                    steady_graph+=1
        if seen!=set(readbacks) or full<1: raise ValueError("missing actual full-wave native graph return")
        if canon is None: canon=measured
        elif canon!=measured: raise ValueError("TP graph evidence differs")
        startup_counts.append(startup)
        decode_counts.append(len(measured))
        steady_graph_counts.append(steady_graph)
    placement=wave[0].get("import_placement","legacy-unrecorded")
    if len(native_hisparse)>1: raise ValueError("mixed native HiSparse enablement")
    hisparse_enabled=next(iter(native_hisparse),None)
    auto_guard=None
    staging=None
    if placement=="auto" and hisparse_enabled:
        from benchmarks.vllm_hma_wave_overlay import MANAGER_PIN
        staged=wave[0].get("staged_admission",False)
        auto_guard=dict(native_allocator_sha256=MANAGER_PIN,main_pool_reclaim_during_async_import=(
            "verified-pages-only" if staged else "rejected"))
        if staged:
            from benchmarks.vllm_hma_admission_boundary import SOURCE_PINS
            events=[json.loads(line) for line in (root/"staged-admission.jsonl").read_bytes().splitlines()]
            snapshots=[event for event in events if event["event"]=="prompt_placement"]
            terminals=[event for event in events if event["event"]=="trace_complete"]
            expected_paths={path:list(placement_canon.values()).count(path)
                            for path in ("native-host","native-resident")}
            if (not snapshots or snapshots[0]["before_decode_ordinal"]!=1
                    or len(terminals)!=1 or (not native and terminals[0]["scheduled_decode_ordinals"]!=512)
                    or type(terminals[0]["pending_native_work"]) is not bool
                    or terminals[0].get("after_native_output",{}).get("requests_remaining")!=0
                    or type(terminals[0]["after_native_output"]["pending_native_work"]) is not bool
                    or (not native and sum(terminals[0]["request_status_counts"].values())!=len(wave))
                    or terminals[0]["verified"]!=len(wave)
                    or any(event["event"]=="admission_stalled" for event in events)
                    or any(not event["decode_barrier_released"] or event["verified"]!=len(wave)
                           or event["placement"]["requests"]!=len(wave)
                           or event["initial_native_host"]!=expected_paths["native-host"]
                           or event["initial_native_resident"]!=expected_paths["native-resident"]
                           for event in snapshots)):
                raise ValueError("missing staged full-wave publication and prompt-placement evidence")
            staging=dict(native_source_pins=SOURCE_PINS,prompt_placement_snapshots=snapshots,
                         trace_complete=terminals[0],placement_evidence_scope=(
                             "scheduler-native planned and confirmed page mappings shared across TP; "
                             "initial imports have per-rank readback; no independent rank miss measurements"))
    result=dict(cache_mode=cache_modes.pop(),requests=len(wave),tp=tp,rank_imports=tp*len(wave),
                native_hisparse_enabled=hisparse_enabled,auto_import_guard=auto_guard,
                staged_admission=staging,
                import_placement=placement,import_placement_paths={path:list(placement_canon.values()).count(path)
                    for path in ("native-host","native-resident")} if placement_canon else None,
                full_batch_graph_steps_per_rank=None if native or clean and not staged_clean else full,
                measured_graph_steps_per_rank=intervals if staged_clean else None,
                host_only_layer_rows_per_rank=host_counts,
                startup_steps_excluded_per_rank=startup_counts,pure_decode_steps_per_rank=decode_counts,
                steady_graph_steps_after_32_per_rank=steady_graph_counts)
    if native:
        result["native_dispatch"]=native_evidence
    return result


def runtime_evidence(root,tp=8):
    records=[json.loads((root/f"runtime-{rank}.json").read_bytes()) for rank in range(tp)]
    config=records[0]["config"]
    if any(row["rank"]!=i or row["config"]!=config for i,row in enumerate(records)):
        raise ValueError("TP runtime scheduling/graph configurations disagree")
    if type(config["async_scheduling"]) is not bool:
        raise ValueError("scheduler async setting has not been resolved")
    return config


def verify_minimax_tp4_capture(root, job, proof, reference, key, length, geom):
    from dataclasses import asdict
    from benchmarks.vllm_hma_ssd import Identity

    if (job.get("tp")!=4 or job.get("repacked_from_tp") is not None or proof.get("tp")!=4
            or proof.get("input_sha256")!=key or job.get("prompt_tokens")!=length):
        raise ValueError("MiniMax TP4 requires a same-TP native P capture")
    keys={f"{role}-{layer}" for role,layer in geom.keys()}
    expected=dict(checkpoint_sha256=job["checkpoint_sha256"],
                  tokenizer_sha256=job["tokenizer_sha256"], input_ids_sha256=key,
                  prompt_tokens=length, first_token=proof["first_token"], tp=4)
    hashes=[]
    seen=None
    for rank in range(4):
        raw=(root/f"rank-{rank}/receipt.json").read_bytes()
        receipt=json.loads(raw)
        ident=Identity(**receipt["identity"])
        ident.validate()
        payload=asdict(ident)
        if (receipt["rank"]!=rank or receipt["schema"]!=geom.schema
                or set(receipt["regions"])!=keys
                or any(payload[field]!=value for field,value in expected.items())
                or seen not in (None, ident)):
            raise ValueError("MiniMax TP4 capture rank or identity mismatch")
        seen=ident
        hashes.append(digest(raw))
    if reference.get("rank_receipt_sha256")!=hashes or proof.get("rank_regions")!=len(keys):
        raise ValueError("MiniMax TP4 reference differs from the sealed rank receipts")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["launch","run","recover-profiled"])
    for s in ("cohort","out"): p.add_argument("--"+s,type=Path,required=True)
    for s in ("argv","model","weights-manifest"): p.add_argument("--"+s,type=Path)
    p.add_argument("--served-model")
    p.add_argument("--evidence-root",type=Path,help="existing failed profiled run to read for offline recovery")
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--v4-hybrid-overlay",action="store_true")
    p.add_argument("--mode",choices=("qualify","natural","clean","profiled"),default="qualify")
    p.add_argument("--import-placement",choices=("auto","host-diagnostic"),
                   help="native resident-first admission (new-run default), or forced-host diagnosis")
    p.add_argument("--staged-admission",action="store_true",
                   help="publish verified imports individually and hold full-wave decode separately")
    p.add_argument("--native-dispatch",action="store_true",
                   help="staged system timing accepting verified partial and empty native scheduling rounds")
    p.add_argument("--fixed-context-length",type=int,
                   help="launch only: pin max-model-len for a matched batch-size sweep")
    p.add_argument("--export-source-layout",action="store_true",
                   help="launch only: export sealed TP4 HMA layout metadata at registration")
    p.add_argument("--allow-output-differences",action="store_true",help="report performance even when equal-length D suffixes differ")
    p.add_argument("--batch",type=int,help="use the first B sealed requests")
    p.add_argument("--warm-tokens",type=int,default=32)
    p.add_argument("--output-policy",choices=("natural","fixed-512"),default="natural")
    p.add_argument("--intervals",type=int,default=480)
    a=p.parse_args()
    if a.export_source_layout and a.action!="launch":
        p.error("--export-source-layout applies only to launch")
    if a.fixed_context_length is not None and a.action!="launch":
        p.error("--fixed-context-length applies only to launch")
    recovering=a.action=="recover-profiled"
    if recovering:
        if a.mode!="profiled" or a.evidence_root is None or a.execute:
            p.error("offline recovery requires --mode profiled, --evidence-root and a fresh --out")
        evidence_root=a.evidence_root.resolve(strict=True)
        if not evidence_root.is_dir() or a.out.exists() or a.out.resolve().is_relative_to(evidence_root):
            p.error("offline recovery requires a fresh output directory outside the evidence directory")
        if any((evidence_root/name).exists() for name in ("complete.json","performance-complete.json")):
            p.error("evidence directory already has a completion report")
    elif a.evidence_root is not None:
        p.error("--evidence-root applies only to recover-profiled")
    else:
        evidence_root=a.out
    cohort=json.loads(a.cohort.read_bytes())
    if a.batch is not None:
        if not 1<=a.batch<=len(cohort): p.error("insufficient sealed cohort for requested B")
        cohort=cohort[:a.batch]
    if a.warm_tokens<1 or a.intervals<1: p.error("positive warmup and interval counts required")
    if a.mode in ("clean","profiled") and (a.output_policy!="fixed-512" or a.warm_tokens!=32):
        p.error("official steady timing requires fixed-512 with 32 warm D outputs")
    if a.mode=="natural" and a.output_policy!="natural":
        p.error("natural evaluation requires EOS enabled")
    wave=[];prompts=[];refs=[];budgets=set();finishes=[];terminal=[];auxiliary_differences=[]
    families=set()
    for entry in cohort:
        root=Path(entry["capture"]).resolve(strict=True)
        ref=json.loads(Path(entry["reference"]).read_bytes())
        ids=json.loads(Path(entry["input_ids"]).read_bytes())
        key=ids_hash(ids)
        if ref.get("output_policy","natural")!=a.output_policy or ref["input_ids_sha256"]!=key:
            p.error("different sealed output policy or prompt digest")
        if ref.get("terminal_at_boundary"):
            if a.output_policy!="natural" or ref.get("finish_reason")!="stop":
                p.error("invalid boundary termination")
            terminal.append(dict(sha=key,tokens=ref["tokens"],finish="stop",decode_outputs=0))
            continue
        proof=json.loads((root/"complete.json").read_bytes())
        finishes.append(ref.get("finish_reason"))
        if a.output_policy=="fixed-512" and (len(ref["tokens"])!=513 or ref["budget"]!=512 or ref.get("finish_reason")!="length"):
            p.error("invalid fixed-512 boundary/continuation reference")
        job=json.loads((root/"job.json").read_bytes())
        if (ref["input_ids_sha256"]!=key or proof["first_token"]!=ref["tokens"][0]
                or key!=job["input_ids_sha256"]):
            raise ValueError("capture and reference differ")
        budgets.add(ref["budget"])
        from benchmarks.vllm_hma_geometry import from_model
        geom=from_model(job["model"])
        families.add(geom.family)
        wave.append(dict(capture=str(root),sha=key,length=len(ids),first=proof["first_token"]))
        if geom.family=="dsv4":
            tp=job["tp"]
            if tp not in (4, 8) or proof["tp"]!=tp:
                raise ValueError("V4 requires a native P capture at the same TP size")
            for rank in range(tp):
                receipt=json.loads((root/f"rank-{rank}/receipt.json").read_bytes())
                ident=receipt["identity"]
                if (receipt["rank"]!=rank or ident["tp"]!=tp or ident["input_ids_sha256"]!=key
                        or ident["first_token"]!=proof["first_token"]):
                    raise ValueError("V4 capture rank or identity differs from the sealed wave")
            if tp==4:
                wave[-1]["tp"]=tp
        elif geom.family=="minimax" and job.get("tp")==4:
            verify_minimax_tp4_capture(root,job,proof,ref,key,len(ids),geom)
            wave[-1]["tp"]=4
        if geom.family!="minimax":
            wave[-1]["layers"]=geom.layers
        auxiliary=ref.get("auxiliary_check",{})
        if auxiliary.get("passed") is False:
            if not a.allow_output_differences:
                raise ValueError("producer auxiliary reference check differs")
            auxiliary_differences.append(dict(index=len(refs),**auxiliary))
        refs.append(ref["tokens"]);prompts.append(ids+[proof["first_token"]])
    if not wave and terminal and a.mode=="natural":
        if a.action=="launch": a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
        else:
            with (a.out/"complete.json").open("x") as f:
                json.dump(dict(mode="natural",offered=len(cohort),terminal=terminal,native_decode_requests=0),f)
        return
    if not wave or (a.mode=="qualify" and len(wave)<2 and a.batch!=1) or len({e["sha"] for e in wave})!=len(wave) or len(budgets)!=1:
        p.error("expected a multi-request cohort with unique inputs and equal budgets")
    if a.action=="launch":
        placement=a.import_placement or "auto"
        staged=a.staged_admission
        native=a.native_dispatch
    else:
        launched_wave=json.loads((evidence_root/"wave.json").read_bytes())
        placements={row.get("import_placement") for row in launched_wave}
        if len(placements)!=1 or not placements<={None,"auto","host-diagnostic"}:
            raise ValueError("inconsistent launched import placement")
        placement=placements.pop()
        if a.import_placement is not None and a.import_placement!=placement:
            raise ValueError("specified import placement differs from launched wave")
        staging={row.get("staged_admission",False) for row in launched_wave}
        if len(staging)!=1:
            raise ValueError("inconsistent launched staged admission")
        staged=staging.pop()
        if a.staged_admission and not staged:
            raise ValueError("specified staged admission differs from launched wave")
        native_modes={row.get("native_dispatch",False) for row in launched_wave}
        if len(native_modes)!=1:
            raise ValueError("inconsistent launched native dispatch")
        native=native_modes.pop()
        if a.native_dispatch and not native:
            raise ValueError("specified native dispatch differs from launched wave")
    if placement is not None:
        for row in wave:
            row["import_placement"]=placement
    if staged:
        for row in wave:
            row["staged_admission"]=True
    timing_plan=dict(mode=a.mode,warm=a.warm_tokens,steps=a.intervals,output_policy=a.output_policy,terminal=terminal)
    if placement is not None:
        timing_plan["import_placement"]=placement
    if staged:
        timing_plan["staged_admission"]=True
    if native:
        if not staged or (a.warm_tokens,a.intervals)!=(32,256):
            p.error("native dispatch requires staged admission and client D32 through D288 timing")
        if a.action=="launch" and os.environ.get("HISPARSE_PD_NSYS_RANGE"):
            p.error("native dispatch uses per-rank graph evidence rather than a synchronized Nsight ordinal range")
        for row in wave:
            row["native_dispatch"]=True
        timing_plan["dispatch_schema"]=NATIVE_DISPATCH_SCHEMA
    try:
        configured_span(a.mode,native)
    except ValueError as error:
        p.error(str(error))
    sizes={e.get("tp",8) for e in wave}
    if len(sizes)!=1 or len(families)!=1:
        raise ValueError("mixed model families or tensor-parallel sizes in wave")
    tp=sizes.pop()
    minimax_tp4=tp==4 and families=={"minimax"}
    if staged and (not minimax_tp4 or placement!="auto" or a.mode not in ("clean","profiled")):
        p.error("staged admission requires TP4 MiniMax auto placement in clean or profiled mode")
    if a.export_source_layout and not minimax_tp4:
        p.error("source layout export requires native TP4 MiniMax")
    if a.mode in ("clean","profiled") and any(len(ref)-1<a.warm_tokens+a.intervals for ref in refs):
        p.error("reference suffix too short to sustain the declared clean/profiling window")
    if a.action=="launch":
        if not all((a.argv,a.model,a.weights_manifest)): p.error("supply argv, model and weights manifest")
        from benchmarks.pressure_service import graph_options,set_option,pop_option
        from benchmarks.vllm_hma_wave_overlay import patch_source, pin_auto_allocator
        import importlib.util
        src=Path(importlib.util.find_spec("vllm").origin).parent
        patch_source((src/"v1/core/sched/scheduler.py").read_bytes())
        if placement=="auto":
            pin_auto_allocator(src/"v1/core/kv_cache_manager.py")
        if staged:
            from benchmarks.vllm_hma_admission_boundary import pin_scheduler_sources
            pin_scheduler_sources(src/"v1")
        if from_model(a.model).family=="dsv4":
            from benchmarks.vllm_dsv4_pd import check_source
            check_source(src)
        if from_model(a.model).family=="glm51":
            from benchmarks.vllm_hma_geometry import pin_glm_sources,preflight
            pin_glm_sources(src)
            preflight(a.model)
        if minimax_tp4:
            from benchmarks.vllm_minimax_repack import check_model, pin_source
            check_model(a.model)
            pin_source(src)
        cmd=json.loads(a.argv.read_bytes())
        for e in wave:
            job=json.loads((Path(e["capture"])/"job.json").read_bytes())
            if (job["checkpoint_sha256"]!=digest(a.weights_manifest.read_bytes())
                    or job["tokenizer_sha256"]!=digest((a.model/"tokenizer.json").read_bytes())):
                raise ValueError("different native checkpoint or tokenizer")
        if any(x.split("=")[0] in ("--kv-transfer-config","--enforce-eager","--enable-prefix-caching") for x in cmd):
            raise ValueError("requires a fresh native graph service without prefix reuse")
        if "serve" in cmd and not cmd[cmd.index("serve")+1].startswith("-"):
            cmd[cmd.index("serve")+1]=str(a.model.resolve())
        else: set_option(cmd,["--model"],str(a.model.resolve()))
        set_option(cmd,["--max-num-seqs"],str(len(wave)))
        set_option(cmd,["--tensor-parallel-size","--tp-size"],str(tp))
        set_option(cmd,["--max-model-len"],str(wave_context_length(wave,next(iter(budgets)),a.fixed_context_length)))
        graph_options(cmd,"vllm",len(wave))
        cmd.extend(["--no-enable-prefix-caching","--kv-transfer-config",json.dumps(dict(
            kv_connector="MiniMaxSSDWaveConnector",kv_connector_module_path="benchmarks.vllm_hma_wave_connector",
            kv_role="kv_consumer",kv_load_failure_policy="fail"))])
        a.out.mkdir(mode=0o700,exist_ok=False,parents=True)
        wf=a.out.resolve()/"wave.json";wf.write_text(json.dumps(wave))
        (a.out/"launch.json").write_text(json.dumps(cmd))
        (a.out/"timing-plan.json").write_text(json.dumps(timing_plan))
        repo=Path(__file__).resolve().parents[1]
        env=dict(os.environ,VLLM_HMA_WAVE_MODE=a.mode,VLLM_USE_V2_MODEL_RUNNER="1",VLLM_HMA_SSD_WAVE=str(wf),VLLM_HMA_SSD_D_OUT=str(a.out.resolve()))
        if native:
            env["VLLM_HMA_NATIVE_DISPATCH"]="1"
        else:
            env.pop("VLLM_HMA_NATIVE_DISPATCH",None)
        env.pop("VLLM_HMA_SOURCE_LAYOUT_OUT",None)
        if a.export_source_layout:
            env["VLLM_HMA_SOURCE_LAYOUT_OUT"]=str(a.out.resolve()/"source-layout.json")
        if from_model(a.model).family == "glm51":
            env["VLLM_GLM_PD_INDEXER"] = "sm80-tail-v1"
        else:
            env.pop("VLLM_GLM_PD_INDEXER", None)
        if env.get("VLLM_DSV4_PD_ABI") != "resident-sm80" or from_model(a.model).family != "dsv4":
            env.pop("VLLM_DSV4_PD_ABI",None)
        if a.v4_hybrid_overlay:
            if from_model(a.model).family!="dsv4":
                raise ValueError("C4 Hybrid overlay requires a V4 model")
            from benchmarks.vllm_dsv4_abi import FILES,patched
            evidence={name:digest(patched(name,(src/path).read_bytes()).encode()) for name,path in FILES.items()}
            (a.out/"c4-abi.json").write_text(json.dumps(evidence))
            env["VLLM_DSV4_PD_ABI"]="c4-v1"
        env["PYTHONPATH"]=os.pathsep.join([str(repo/"benchmarks/vllm_pd_probe"),str(repo),env.get("PYTHONPATH","")])
        if a.execute: os.execvpe(cmd[0],cmd,env)
        return
    if launched_wave!=wave or not a.served_model:
        raise ValueError("different launched wave or missing served model alias")
    host_layout=None
    if minimax_tp4:
        from benchmarks.vllm_minimax_host import validate_receipts
        host_layout=validate_receipts(evidence_root,tp)
    budget=budgets.pop()
    # Historical qualification references end one token earlier (P boundary included).
    d_budget=budget if all(finishes) else budget-1
    body=dict(model=a.served_model,prompt=prompts,max_tokens=d_budget,temperature=0,ignore_eos=a.output_policy=="fixed-512",return_token_ids=True)
    if a.mode!="qualify" or (a.out/"timing-plan.json").exists():
        if json.loads((evidence_root/"timing-plan.json").read_bytes())!=timing_plan:
            raise ValueError("different launched measurement plan")
    from benchmarks.vllm_hma_wave_timing import compare_outputs, output_summary, recover_timing, stream_wave, validate_profile

    def save_outputs(outputs):
        with (a.out/"private-client-outputs.json").open("x") as f:
            json.dump(outputs,f)

    def write_result(result,comparison):
        if host_layout is not None:
            result["minimax_host_layout"]=host_layout
        result["output_comparison"]=comparison
        result["producer_auxiliary_differences"]=auxiliary_differences
        if not comparison["exact_match"] and not a.allow_output_differences:
            raise ValueError("native reference suffix differs")
        host_audits=sorted(evidence_root.glob("post-admission-host-rank-*.json"))
        swap_audits=sorted(evidence_root.glob("swap-plan-rank-*-dispatch-*.json"))
        if swap_audits:
            swap_receipts=[json.loads(path.read_bytes()) for path in swap_audits]
            protocol,summary=validate_swap_plan_receipts(swap_receipts,tp,len(wave))
            result.update(timing_qualified=False,swap_plan_protocol=protocol,swap_plan_audit=summary)
        if host_audits:
            receipts=[json.loads(path.read_bytes()) for path in host_audits]
            if (len(receipts)!=tp or sorted(row["rank"] for row in receipts)!=list(range(tp))
                    or any(row["timing_qualified"] is not False for row in receipts)):
                raise ValueError("incomplete post-admission host diagnostic receipts")
            result.update(timing_qualified=False,post_admission_host_audit=[
                {field:row[field] for field in ("rank","local_ok","changed_bytes","error_type","layer_errors")}
                for row in receipts
            ])
            filename="post-admission-host-diagnostic.json"
        elif swap_audits:
            filename="swap-plan-diagnostic.json"
        else:
            filename="complete.json" if comparison["exact_match"] and not auxiliary_differences else "performance-complete.json"
        with (a.out/filename).open("x") as f:
            json.dump(result,f)

    if a.mode in ("clean","profiled"):
        if recovering:
            saved_rows=(evidence_root/"private-client-outputs.json").read_bytes()
            saved_checks=(evidence_root/"reference-check.json").read_bytes()
            timing=recover_timing(json.loads(saved_rows),json.loads(saved_checks),refs,a.warm_tokens,a.intervals,
                                  allow_output_differences=a.allow_output_differences)
        else:
            timing=stream_wave(a.url,body,refs,a.warm_tokens,a.intervals,
                               allow_output_differences=a.allow_output_differences,save_outputs=save_outputs)
        comparison=timing.pop("output_comparison")
        if not recovering:
            with (a.out/"reference-check.json").open("x") as f:
                json.dump(comparison["per_request"],f)
        if any(row["finish"]!="length" or len(row["tokens"])!=512 for row in timing["per_request"]):
            raise ValueError("wrong fixed-512 D finish or count")
        evidence=verify(evidence_root,wave,clean=a.mode=="clean",tp=tp,warm=a.warm_tokens,intervals=a.intervals)
        evidence["resolved_runtime"]=runtime_evidence(evidence_root,tp)
        if a.mode=="profiled" and not native:
            profile_evidence=validate_profile(evidence_root,wave,a.warm_tokens,a.intervals,tp=tp)
            if profile_evidence["startup_steps_excluded_per_rank"]!=evidence["startup_steps_excluded_per_rank"]:
                raise ValueError("conflicting excluded startup counts")
            evidence.update(profile_evidence)
        plan=dict(wave=wave,cmd=json.loads((evidence_root/"launch.json").read_bytes()),served_model=a.served_model,
                  refs=refs,producer_auxiliary_differences=auxiliary_differences,warm=a.warm_tokens,steps=a.intervals,output_policy=a.output_policy,
                  ignore_eos=body["ignore_eos"],max_tokens=body["max_tokens"],runtime=evidence["resolved_runtime"])
        if host_layout is not None:
            plan["minimax_host_layout"]=host_layout
        result=dict(mode=a.mode,pair_sha256=digest(json.dumps(plan,sort_keys=True).encode()),
                    timing=timing,evidence=evidence,output_policy=a.output_policy,max_tokens=body["max_tokens"],
                    boundary_tokens=[e["first"] for e in wave])
        if native:
            result["dispatch_schema"]=NATIVE_DISPATCH_SCHEMA
        if recovering:
            result["offline_recovery"]=dict(source_directory=str(evidence_root),
                                             private_client_outputs_sha256=digest(saved_rows),
                                             reference_check_sha256=digest(saved_checks))
            a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
            save_outputs(timing["per_request"])
            with (a.out/"reference-check.json").open("x") as f:
                json.dump(comparison["per_request"],f)
        write_result(result,comparison)
        return
    with urlopen(Request(a.url.rstrip("/")+"/v1/completions",json.dumps(body).encode(),
                         {"Content-Type":"application/json"}),timeout=3600) as response:
        choices=json.load(response)["choices"]
    # Preserve the actual decoder output before an accuracy assertion can fail.
    # These private diagnostics do not certify a successful continuation.
    save_outputs(choices)
    if (len(choices)!=len(refs) or any(type(c["index"]) is not int for c in choices)
            or {c["index"] for c in choices}!=set(range(len(refs)))):
        raise ValueError("incomplete wave response")
    ordered=sorted(choices,key=lambda c:c["index"])
    if any(not isinstance(c["token_ids"],list) or any(type(t) is not int for t in c["token_ids"])
           for c in ordered):
        raise ValueError("invalid native token IDs")
    checks=compare_outputs([c["token_ids"] for c in ordered],refs)
    with (a.out/"reference-check.json").open("x") as f:
        json.dump(checks,f)
    result=verify(a.out,wave,clean=a.mode=="natural",tp=tp)
    result.update(mode=a.mode,policy=a.output_policy,offered=len(cohort),terminal=terminal,
                  max_tokens=body["max_tokens"],ignore_eos=body["ignore_eos"],resolved_runtime=runtime_evidence(a.out,tp),
                  completions=[dict(sha=wave[c["index"]]["sha"],boundary=wave[c["index"]]["first"],
                                    decode_tokens=c["token_ids"],finish=c.get("finish_reason")) for c in choices])
    with (a.out/"diagnostic-summary.json").open("x") as f: json.dump(result,f)
    for c in choices:
        if len(c["token_ids"])!=len(refs[c["index"]])-1:
            raise ValueError("native suffix length differs")
        finish=c.get("finish_reason")
        if finish not in ("stop","length") or finishes[c["index"]] and finish!=finishes[c["index"]]:
            raise ValueError("natural finish differs from boundary control")
    write_result(result,output_summary(checks))


if __name__=="__main__": main()
