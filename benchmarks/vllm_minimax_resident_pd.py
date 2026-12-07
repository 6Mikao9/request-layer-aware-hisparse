"""Canonical TP4 MiniMax SSD rows for an ordinary, HiSparse-disabled cache."""

from dataclasses import asdict
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from benchmarks.vllm_hma_geometry import MINIMAX, live, registered_tensor
from benchmarks.vllm_hma_ssd import NativeRows, check, digest
from benchmarks.vllm_hma_producer import physical_rows


PAGE_TOKENS = 128
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _layout_key(name, field):
    match = LAYER.search(name)
    if not match:
        raise ValueError(f"unrecognized MiniMax cache layer {name}")
    return field, int(match[1])


def validate_source_layout(layout, identity):
    """Bind an explicit source layout manifest to the sealed HMA receipt digest."""
    if (identity.tp != 4 or not isinstance(layout, list)
            or digest(json.dumps(layout,separators=(",",":")).encode()) != identity.runtime_layout_sha256):
        raise ValueError("source HMA layout differs from the sealed TP4 capture")
    keys = set()
    for group, key, name, page, width, dtype, shape, strides in layout:
        field, layer = key
        stride_len = 1 + len(shape)
        channels = 256 if field == "main" else 128
        allowed_shapes = [[page,channels], [page,1,channels]]
        if (type(group) is not int or group < 0 or (field,layer) != _layout_key(name,field)
                or (field,layer) in keys or field not in ("main","index") or page != PAGE_TOKENS
                or width != channels*2 or dtype != "torch.bfloat16" or shape not in allowed_shapes
                or len(strides) != stride_len or strides[-1] != 1 or strides[1] != channels
                or strides[0] < page*channels):
            raise ValueError("unsupported canonical source HMA row layout")
        keys.add((field,layer))
    if keys != set(MINIMAX.keys()):
        raise ValueError("source HMA layout lacks the complete 60-layer main/index map")


def export_source_layout(worker, caches, output, expected_sha256):
    """Export the P-compatible HMA layout from a hybrid worker without reading token data."""
    if (live(worker)!=MINIMAX or worker.vllm_config.parallel_config.tensor_parallel_size!=4
            or worker.vllm_config.attention_config.hisparse_config is None):
        raise ValueError("source witness requires native TP4 MiniMax hybrid caches")
    groups=worker.kv_cache_config.kv_cache_groups
    sizes=worker.block_tables.kernel_block_sizes
    if len(sizes)!=len(groups):
        raise ValueError("source witness group and kernel-page counts differ")
    layout=[]
    for i,group in enumerate(groups):
        kind=type(group.kv_cache_spec).__name__
        role=group.role.value
        if kind=="HiSparseResidentSpec":
            field="main"
        elif role=="hisparse_indexer":
            field="index"
        elif role=="hisparse_source" or kind=="HiSparseHotSpec":
            continue
        else:
            raise ValueError("unrecognized HMA source group")
        page=int(sizes[i])
        for name in group.layer_names:
            tensor,width=registered_tensor(caches[name],field,page,MINIMAX)
            layout.append([i,list(_layout_key(name,field)),name,page,width,str(tensor.dtype),
                           list(tensor.shape[1:]),list(tensor.stride())])
    validate_source_layout(layout,SimpleNamespace(tp=4,runtime_layout_sha256=expected_sha256))
    output=Path(output)
    with os.fdopen(os.open(output,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),"w",encoding="utf-8") as file:
        json.dump(layout,file,separators=(",",":"))
    return expected_sha256


def install_plain_admission_guard(manager_cls):
    """Fail a fixed SSD cohort when native async admission cannot allocate it."""
    allocate=manager_cls.allocate_slots
    if getattr(allocate,"_minimax_plain_ssd_guard",False):
        return

    @wraps(allocate)
    def guarded(manager,request,*args,**kwargs):
        result=allocate(manager,request,*args,**kwargs)
        if (result is None and getattr(request,"_minimax_plain_ssd_import",False)
                and kwargs.get("delay_cache_blocks") and kwargs.get("num_external_computed_tokens",0)>0):
            raise ValueError("ordinary TP4 SSD cohort does not fit native fixed-wave admission")
        return result

    guarded._minimax_plain_ssd_guard=True
    manager_cls.allocate_slots=guarded


def plain_regions(worker, caches, blocks, length):
    """Resolve the actual standard KV manager block tables and physical row views."""
    config = worker.vllm_config
    native = worker.kv_cache_config
    if (config.attention_config.hisparse_config is not None
            or config.parallel_config.tensor_parallel_size != 4
            or getattr(native,"hisparse_host_num_blocks",None) is not None):
        raise ValueError("resident path requires ordinary TP4 KV cache with HiSparse disabled")
    groups = native.kv_cache_groups
    if len(groups) != len(blocks) or len(groups) != len(worker.kernel_block_sizes):
        raise ValueError("ordinary KV groups and destination tables differ")
    regions, layout = {}, []
    for group_id,(group,pages,page) in enumerate(zip(groups,blocks,worker.kernel_block_sizes)):
        if group.role.value != "default" or page != PAGE_TOKENS:
            raise ValueError("unsupported plain MiniMax KV group role or kernel page")
        spec = group.kv_cache_spec
        for name in group.layer_names:
            own = spec.kv_cache_specs[name] if type(spec).__name__=="UniformTypeKVCacheSpecs" else spec
            kind = type(own).__name__
            if kind=="FullAttentionSpec" and own.head_size_v==128:
                field, channels = "main",256
            elif kind=="MLAAttentionSpec" and own.cache_role.value=="indexer":
                field, channels = "index",128
            else:
                raise ValueError("unsupported plain MiniMax cache spec")
            key = _layout_key(name,field)
            tensor = caches[name]
            module=worker.compilation_config.static_forward_context[name]
            if (key in regions or own.num_kv_heads!=1 or own.head_size!=128 or own.block_size!=page
                    or str(own.dtype)!="torch.bfloat16" or str(tensor.dtype)!="torch.bfloat16"
                    or tuple(tensor.shape[1:]) not in ((1,page,channels),(page,channels))
                    or tensor.stride(-1)!=1 or tensor.stride(-2)!=channels
                    or getattr(module,"hisparse_cache",None) is not None):
                raise ValueError("plain MiniMax layer dtype, head, page or shape differs")
            view=NativeRows(tensor,channels*2)
            slots=physical_rows(pages,length,page,1,tensor.shape[0])
            regions[key]=(view,slots)
            layout.append((group_id,key,name,page,channels*2,str(tensor.dtype),
                           list(tensor.shape[1:]),list(tensor.stride())))
    if set(regions)!=set(MINIMAX.keys()):
        raise ValueError("ordinary KV cache lacks every MiniMax main/index region")
    return regions,digest(json.dumps(layout,separators=(",",":")).encode())


def transfer_plain(root, identity, rank, regions, source_layout):
    """Restore and byte-verify canonical prefill rows against the original rank digest."""
    validate_source_layout(source_layout,identity)
    check(regions,identity,rank,MINIMAX)
    directory=root/f"rank-{rank}"
    receipt=json.loads((directory/"receipt.json").read_bytes())
    if (receipt["schema"]!=MINIMAX.schema or receipt["rank"]!=rank
            or receipt["identity"]!=asdict(identity)
            or set(receipt["regions"])!={f"{role}-{layer}" for role,layer in MINIMAX.keys()}):
        raise ValueError("invalid plain restore source rank receipt")
    for (field,layer),(view,slots) in regions.items():
        key=f"{field}-{layer}"
        width,expected=receipt["regions"][key]
        if width!=view.shape[1] or width!=(MINIMAX.main_width if field=="main" else MINIMAX.index_width):
            raise ValueError("plain restore source and destination row width differ")
        source_hash,readback_hash=hashlib.sha256(),hashlib.sha256()
        with (directory/key).open("rb") as source:
            for start in range(0,len(slots),512):
                dest=slots[start:start+512]
                raw=source.read(len(dest)*width)
                if len(raw)!=len(dest)*width:
                    raise ValueError("short plain restore source region")
                source_hash.update(raw)
                view[dest]=np.frombuffer(raw,dtype=np.uint8).reshape(len(dest),width)
                readback_hash.update(view[dest].tobytes(order="C"))
            if source.read(1) or source_hash.hexdigest()!=expected or readback_hash.hexdigest()!=expected:
                raise ValueError("plain restore source digest or destination readback differs")


def resident_command(cmd, model, batch, context):
    """Keep the native sparse backend with a regular GPU KV allocation."""
    from benchmarks.pressure_service import graph_options, pop_option, set_option

    cmd=list(cmd)
    if any(arg.split("=")[0] in ("--kv-transfer-config","--enforce-eager","--enable-prefix-caching")
           or arg.startswith(("--attention-config.","--hisparse"))
           for arg in cmd):
        raise ValueError("need an unambiguous native base command without prefix reuse or an explicit connector")
    raw=pop_option(cmd,{"--attention-config"})
    attention=json.loads(raw) if raw else {}
    if not isinstance(attention,dict):
        raise ValueError("expected an attention-config JSON object")
    attention.pop("hisparse_config",None)
    if attention:
        cmd.extend(["--attention-config",json.dumps(attention)])
    if "serve" in cmd and not cmd[cmd.index("serve")+1].startswith("-"):
        cmd[cmd.index("serve")+1]=str(model.resolve())
    else:
        set_option(cmd,["--model"],str(model.resolve()))
    set_option(cmd,["--max-num-seqs"],str(batch))
    set_option(cmd,["--tensor-parallel-size","--tp-size"],"4")
    set_option(cmd,["--max-model-len"],str(context))
    graph_options(cmd,"vllm",batch)
    cmd.extend(["--no-enable-prefix-caching","--kv-transfer-config",json.dumps(dict(
        kv_connector="MiniMaxResidentSSDConnector",kv_connector_module_path=__name__
        if __name__!="__main__" else "benchmarks.vllm_minimax_resident_pd",
        kv_role="kv_consumer",kv_load_failure_policy="fail"))])
    return cmd


def __getattr__(name):
    """Keep the CPU bridge importable outside the pinned vLLM container."""
    if name!="MiniMaxResidentSSDConnector":
        raise AttributeError(name)
    from pathlib import Path
    import os

    import torch.distributed as dist
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole

    from benchmarks import vllm_hma_wave_connector as native
    from benchmarks.vllm_hma_geometry import geometry
    from benchmarks.vllm_hma_producer import ids_hash
    from benchmarks.vllm_hma_ssd import Identity

    class MiniMaxResidentSSDConnector(native.MiniMaxSSDWaveConnector):
        def __init__(self, vllm_config, role, kv_cache_config):
            KVConnectorBase_V1.__init__(self,vllm_config,role,kv_cache_config)
            if (vllm_config.attention_config.hisparse_config is not None
                    or vllm_config.parallel_config.tensor_parallel_size!=4
                    or geometry(vllm_config.model_config.hf_text_config)!=MINIMAX):
                raise ValueError("resident SSD requires native TP4 MiniMax with HiSparse disabled")
            if role==KVConnectorRole.SCHEDULER:
                from vllm.v1.core import kv_cache_manager
                from benchmarks.vllm_hma_wave_overlay import pin_auto_allocator
                pin_auto_allocator(kv_cache_manager.__file__)
                install_plain_admission_guard(kv_cache_manager.KVCacheManager)
            self.entries={}
            self.source_layout=json.loads(Path(os.environ["MM_RESIDENT_SOURCE_LAYOUT"]).read_bytes())
            for row in json.loads(Path(os.environ["VLLM_HMA_SSD_WAVE"]).read_bytes()):
                root=Path(row["capture"])
                identity=Identity(**json.loads((root/"rank-0/receipt.json").read_bytes())["identity"])
                identity.validate()
                validate_source_layout(self.source_layout,identity)
                if (row["cache_mode"],row["tp"],row["sha"],row["length"],row["first"])!=(
                        "resident",4,identity.input_ids_sha256,identity.prompt_tokens,identity.first_token):
                    raise ValueError("resident SSD capture differs from launched wave")
                self.entries[row["sha"]]=(root,identity)
            self.pending=[]
            self.assigned={}
            self.ready=set()
            self.failed=set()
            self.seen=set()
            self.invalid=False
            self.block_owners=set()

        def get_num_new_matched_tokens(self,request,num_computed_tokens):
            ids=request.prompt_token_ids
            entry=self.entries.get(ids_hash(ids[:-1]))
            if not entry or num_computed_tokens or ids[-1]!=entry[1].first_token:
                raise ValueError("resident SSD requires an identical captured prefix and boundary")
            request.hisparse_host_import=False
            request._minimax_plain_ssd_import=True
            self.assigned[request.request_id]=entry[1].input_ids_sha256
            return len(ids)-1,True

        def update_state_after_alloc(self,request,blocks,num_external_tokens):
            if not num_external_tokens:
                return
            key=self.assigned[request.request_id]
            if (num_external_tokens!=self.entries[key][1].prompt_tokens or request.hisparse_host_import
                    or request.hisparse_host_import_pending):
                raise ValueError("resident SSD request was not allocated in ordinary KV cache")
            self.pending.append((request.request_id,key,blocks.get_block_ids()))

        def start_load_kv(self,forward_context,**kwargs):
            rank,world=dist.get_rank(),dist.get_world_size()
            if world!=4 or rank!=get_tensor_model_parallel_rank():
                raise ValueError("resident SSD requires four distinct native TP heads")
            for rid,key,blocks in self._get_connector_metadata().items:
                root,identity=self.entries[key]
                error=None
                layout=None
                try:
                    if self.invalid or rid in self.seen:
                        raise ValueError("repeated or failed resident SSD import")
                    pages=(identity.prompt_tokens+PAGE_TOKENS-1)//PAGE_TOKENS
                    claims={(group,block) for group,table in enumerate(blocks) for block in table[:pages]}
                    if self.block_owners.intersection(claims):
                        raise ValueError("ordinary KV blocks are shared by separate SSD requests")
                    regions,layout=plain_regions(native.WORKER,self.caches,blocks,identity.prompt_tokens)
                    transfer_plain(root,identity,rank,regions,self.source_layout)
                    self.block_owners.update(claims)
                except Exception as failure:
                    error=f"{type(failure).__name__}: {failure}"
                votes=[None]*world
                dist.all_gather_object(votes,(error,layout))
                error=str(votes) if any(err is not None or sha!=layout for err,sha in votes) else None
                self.seen.add(rid)
                path=Path(os.environ["VLLM_HMA_SSD_D_OUT"])/f"import-{digest(rid.encode())[:20]}-{rank}.json"
                with path.open("x") as receipt:
                    json.dump(dict(rank=rank,world_size=world,key=key,tokens=identity.prompt_tokens,
                                   first=identity.first_token,host_only_layer_rows=0,cache_mode="resident",
                                   native_hisparse_enabled=False,import_placement="auto",
                                   placement_path="native-resident",
                                   source_layout_sha256=identity.runtime_layout_sha256,
                                   plain_layout_sha256=layout,ok=error is None,error=error),receipt)
                if error:
                    self.invalid=True
                    self.failed.update(self.seen)
                    self.ready.clear()
                else:
                    self.ready.add(rid)

    globals()[name]=MiniMaxResidentSSDConnector
    return MiniMaxResidentSSDConnector


PLAIN_PINS = {
    "v1/worker/gpu/attn_utils.py": "e82918f41ac9378994b41342ecc308544e5390af27df4180a59ec93f1d306c0f",
    "v1/kv_cache_interface.py": "6218ab06b1b2a433398ceff4894717f1bb6be68d85af2e01ad4339ff39b9b024",
    "model_executor/layers/attention/attention.py": "64a1b218f04a7178d9d41c12fc6ae08f6cff648031bf118216019a48d15572c7",
}


def resident_cohort(cohort, count, layout, allow_output_differences):
    from pathlib import Path

    from benchmarks.vllm_hma_geometry import from_model
    from benchmarks.vllm_hma_producer import ids_hash
    from benchmarks.vllm_hma_ssd import Identity
    from benchmarks.vllm_hma_wave import verify_minimax_tp4_capture

    entries=json.loads(cohort.read_bytes())
    if count is not None:
        if not 1<=count<=len(entries):
            raise ValueError("requested B exceeds sealed producer cohort")
        entries=entries[:count]
    wave,prompts,refs,auxiliary=[],[],[],[]
    for entry in entries:
        root=Path(entry["capture"]).resolve(strict=True)
        job=json.loads((root/"job.json").read_bytes())
        proof=json.loads((root/"complete.json").read_bytes())
        ref=json.loads(Path(entry["reference"]).read_bytes())
        ids=json.loads(Path(entry["input_ids"]).read_bytes())
        key=ids_hash(ids)
        if (from_model(job["model"])!=MINIMAX or ref.get("output_policy")!="fixed-512"
                or ref.get("finish_reason")!="length" or ref.get("budget")!=512
                or len(ref["tokens"])!=513 or ref.get("input_ids_sha256")!=key
                or ref["tokens"][0]!=proof["first_token"]):
            raise ValueError("resident requires a sealed TP4 MiniMax fixed-512 continuation")
        verify_minimax_tp4_capture(root,job,proof,ref,key,len(ids),MINIMAX)
        identity=Identity(**json.loads((root/"rank-0/receipt.json").read_bytes())["identity"])
        validate_source_layout(layout,identity)
        if ref.get("auxiliary_check",{}).get("passed") is False:
            if not allow_output_differences:
                raise ValueError("producer auxiliary reference check differs")
            auxiliary.append(dict(index=len(wave),**ref["auxiliary_check"]))
        wave.append(dict(capture=str(root),sha=key,length=len(ids),first=identity.first_token,
                         cache_mode="resident",import_placement="auto",tp=4))
        refs.append(ref["tokens"])
        prompts.append([*ids,identity.first_token])
    if not wave or len({row["sha"] for row in wave})!=len(wave):
        raise ValueError("resident needs a nonempty unique-input cohort")
    return wave,prompts,refs,auxiliary


def main(argv=None):
    import argparse
    import importlib.util
    import os
    from pathlib import Path
    import sys

    from benchmarks import vllm_hma_wave as wave_driver
    from benchmarks.vllm_hma_geometry import from_model
    from benchmarks.vllm_hma_producer import pin_live_engine
    from benchmarks.vllm_hma_wave_timing import stream_wave, validate_profile

    router=argparse.ArgumentParser(add_help=False)
    router.add_argument("--cache-mode",choices=("resident","hybrid"),default="hybrid")
    common,args=router.parse_known_args(argv)
    if common.cache_mode=="hybrid":
        saved=sys.argv
        try:
            sys.argv=[saved[0],*args]
            wave_driver.main()
        finally:
            sys.argv=saved
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["launch","run"])
    for option in ("cohort","out","source-layout"):
        p.add_argument("--"+option,type=Path,required=True)
    for option in ("argv","model","weights-manifest"):
        p.add_argument("--"+option,type=Path)
    p.add_argument("--batch",type=int)
    p.add_argument("--mode",choices=("clean","profiled"),default="profiled")
    p.add_argument("--served-model")
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--intervals",type=int,default=256)
    p.add_argument("--allow-output-differences",action="store_true")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args(args)
    if not 1<=a.intervals<=480:
        p.error("require a measured window within the 512 D tokens")
    os.umask(0o077)
    source=json.loads(a.source_layout.read_bytes())
    wave,prompts,refs,auxiliary=resident_cohort(a.cohort,a.batch,source,a.allow_output_differences)
    source_digest=digest(json.dumps(source,separators=(",",":")).encode())
    out=a.out.resolve()
    plan=dict(cache_mode="resident",mode=a.mode,warm=32,steps=a.intervals,source_layout_sha256=source_digest)
    if a.action=="launch":
        if not all((a.model,a.argv,a.weights_manifest)) or from_model(a.model)!=MINIMAX:
            p.error("launch requires the native MiniMax model, argv and weight manifest")
        pin_live_engine()
        module_root=Path(importlib.util.find_spec("vllm").origin).parent
        for name,expected in PLAIN_PINS.items():
            if digest((module_root/name).read_bytes())!=expected:
                raise ValueError(f"different native ordinary cache source {name}")
        weights=digest(a.weights_manifest.read_bytes())
        tokenizer=digest((a.model/"tokenizer.json").read_bytes())
        for row in wave:
            job=json.loads((Path(row["capture"])/"job.json").read_bytes())
            if (job["checkpoint_sha256"],job["tokenizer_sha256"])!=(weights,tokenizer):
                raise ValueError("resident launch checkpoint or tokenizer differs from producer")
        cmd=resident_command(json.loads(a.argv.read_bytes()),a.model,len(wave),max(map(len,prompts))+512)
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        for name,value in (("wave.json",wave),("resident-plan.json",plan),("launch.json",cmd),("source-layout.json",source)):
            (out/name).write_text(json.dumps(value))
        repo=Path(__file__).resolve().parents[1]
        env=dict(os.environ,VLLM_HMA_WAVE_MODE=a.mode,VLLM_USE_V2_MODEL_RUNNER="1",
                 VLLM_HMA_SSD_WAVE=str(out/"wave.json"),VLLM_HMA_SSD_D_OUT=str(out),
                 MM_RESIDENT_SOURCE_LAYOUT=str(out/"source-layout.json"))
        env["PYTHONPATH"]=os.pathsep.join([str(repo/"benchmarks/vllm_pd_probe"),str(repo),env.get("PYTHONPATH","")])
        if a.execute:
            os.execvpe(cmd[0],cmd,env)
        return

    if (not a.served_model or json.loads((out/"wave.json").read_bytes())!=wave
            or json.loads((out/"resident-plan.json").read_bytes())!=plan):
        raise ValueError("resident run differs from the sealed launch")

    def save(name,value):
        with (out/name).open("x") as file:
            json.dump(value,file)

    timing=stream_wave(a.url,dict(model=a.served_model,prompt=prompts,max_tokens=512,temperature=0,
                                 ignore_eos=True,return_token_ids=True),refs,32,a.intervals,
                       allow_output_differences=a.allow_output_differences,
                       save_outputs=lambda rows:save("private-client-outputs.json",rows))
    if any(row["finish"]!="length" for row in timing["per_request"]):
        raise ValueError("resident fixed-512 wave did not complete")
    comparison=timing.pop("output_comparison")
    evidence=wave_driver.verify(out,wave,clean=a.mode=="clean",tp=4)
    plain_layouts=set()
    for receipt in out.glob("import-*.json"):
        row=json.loads(receipt.read_bytes())
        if (row.get("source_layout_sha256")!=source_digest or row.get("native_hisparse_enabled") is not False
                or not isinstance(row.get("plain_layout_sha256"),str)):
            raise ValueError("missing plain layout, source identity or disabled-HiSparse proof")
        plain_layouts.add(row["plain_layout_sha256"])
    if len(plain_layouts)!=1:
        raise ValueError("ordinary destination layout differs across rank or request receipts")
    if a.mode=="profiled":
        profile=validate_profile(out,wave,32,a.intervals,tp=4)
        if profile["startup_steps_excluded_per_rank"]!=evidence["startup_steps_excluded_per_rank"]:
            raise ValueError("conflicting resident startup Graph evidence")
        evidence.update(profile)
    evidence["resolved_runtime"]=wave_driver.runtime_evidence(out,4)
    evidence["plain_layout_sha256"]=plain_layouts.pop()
    pair=dict(launch=json.loads((out/"launch.json").read_bytes()),model=a.served_model,wave=wave,
              refs=refs,source_layout_sha256=source_digest,steps=a.intervals,runtime=evidence["resolved_runtime"],
              auxiliary=auxiliary,plain_layout_sha256=evidence["plain_layout_sha256"])
    save("complete.json" if comparison["exact_match"] and not auxiliary else "performance-complete.json",
         dict(mode=a.mode,cache_mode="resident",pair_sha256=digest(json.dumps(pair,sort_keys=True).encode()),
              timing=timing,evidence=evidence,output_comparison=comparison,producer_auxiliary_differences=auxiliary))


if __name__=="__main__":
    main()
