"""r29 asynchronous destination admission after all native ranks verify readback."""
from dataclasses import asdict,dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from benchmarks.vllm_hma_ssd import import_chunk_rows, registered_view
import numpy as np
import torch.distributed as dist
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,KVConnectorMetadata,KVConnectorTransferResults,SupportsHMA)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import _get_hisparse_cache
from benchmarks.vllm_hma_geometry import live, registered_tensor, MINIMAX
from benchmarks.vllm_hma_ssd import Identity,NativeRows,digest
from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_verified_resident_backing import ENV as VERIFIED_RESIDENT_BACKING_ENV, table_witness

WORKER=None
WAVE_READBACKS={}
POST_ADMISSION_AUDIT=None


def verified_resident_host_backing(blocks, hosts, tokens):
    """Bind the host rows checked by the TP4 adapter to the offered page table."""
    page_size=128
    if type(tokens) is not int or tokens <= 0 or set(hosts)!=set(range(60)):
        raise ValueError("resident backing requires all sixty verified MiniMax host layers")
    page_count=(tokens+page_size-1)//page_size
    table=list(blocks[0][:page_count])
    witness = table_witness(table, tokens)
    offsets=np.arange(tokens,dtype=np.int64)
    expected=np.asarray(table,dtype=np.int64)[offsets//page_size]*page_size+offsets%page_size
    for _,slots,skip_write in hosts.values():
        if skip_write is not False or not np.array_equal(slots,expected):
            raise ValueError("resident backing differs from the verified TP4 host write mapping")
    return witness


@dataclass
class Imports(KVConnectorMetadata):
    items: list


def locations(blocks,logical_size,n,page_size,capacity,nullable=False):
    if logical_size%page_size:
        raise ValueError("incompatible native block sizes")
    count=(n+logical_size-1)//logical_size
    if len(blocks)<count:
        raise ValueError("incomplete destination table")
    slots=np.arange(n,dtype=np.int64)
    pool=np.asarray(blocks[:count],dtype=np.int64)
    if len(set(pool[pool!=0]))!=np.count_nonzero(pool) or np.any(pool<0):
        raise ValueError("aliased or negative block ID")
    pages=pool[slots//logical_size]
    rows=pages*logical_size+slots%logical_size
    if (not nullable and np.any(pages==0)) or np.any(rows>=capacity):
        raise ValueError("invalid destination page")
    return np.where(pages!=0,rows,-1)


def mapped_regions(w,caches,blocks,ident):
    geom=live(w)
    n=ident.prompt_tokens
    regions,hosts,layout={},{},[]
    for i,g in enumerate(w.kv_cache_config.kv_cache_groups):
        role=g.role.value
        kind=type(g.kv_cache_spec).__name__
        logical=g.kv_cache_spec.block_size
        size=w.block_tables.kernel_block_sizes[i]
        for name in g.layer_names:
            match=re.search(r"(?:^|\.)layers\.(\d+)\.",name)
            if not match: raise ValueError("unknown layer name "+name)
            layer=int(match[1])
            if kind=="HiSparseHotSpec": continue
            if role=="hisparse_source":
                handle=_get_hisparse_cache(w.compilation_config.static_forward_context,name)
                view=NativeRows(handle.runtime.host_cache,geom.main_width)
                slots=locations(blocks[i],logical,n,size,view.shape[0])
                if layer in hosts: raise ValueError("duplicate host layer")
                region=handle.runtime.shared_host_region
                if geom.family=="minimax" and region is not None and not hasattr(region,"_minimax_owner"):
                    raise ValueError("unsharded MiniMax HMA host pool")
                from benchmarks.vllm_minimax_host import writer
                hosts[layer]=(view,slots,not writer(region,dist.get_rank()))
                continue
            field="main" if kind=="HiSparseResidentSpec" else "index" if role=="hisparse_indexer" else None
            if field is None: raise ValueError("unsupported native cache role")
            tensor,width=registered_tensor(caches[name],field,size,geom)
            view=registered_view(tensor,width,field,geom)
            slots=locations(blocks[i],logical,n,size,view.shape[0],field=="main")
            if slots[-1]<0: raise ValueError("missing resident boundary page")
            key=(field,layer)
            if key in regions: raise ValueError("duplicate destination")
            regions[key]=(view,slots)
            layout.append((i,key,name,size,width,str(tensor.dtype),list(tensor.shape[1:]),list(tensor.stride())))
    if set(regions)!=set(geom.keys()) or set(hosts)!=set(range(geom.layers)):
        raise ValueError("incomplete native destination")
    if digest(json.dumps(layout,separators=(",",":")).encode())!=ident.runtime_layout_sha256:
        raise ValueError("different P/D layout")
    return regions,hosts


def transfer(directory,ident,regions,hosts,rank,verify,geom=MINIMAX):
    chunk_rows=import_chunk_rows()
    receipt=json.loads((directory/"receipt.json").read_bytes())
    if (receipt["schema"]!=geom.schema or receipt["identity"]!=asdict(ident) or receipt["rank"]!=rank
            or set(receipt["regions"])!={f"{a}-{b}" for a,b in geom.keys()}):
        raise ValueError("rank source identity mismatch")
    for (role,layer),(view,slots) in regions.items():
        key=f"{role}-{layer}"
        width,expected=receipt["regions"][key]
        if width!=view.shape[1]: raise ValueError("wrong source width")
        checksum=hashlib.sha256()
        with (directory/key).open("rb") as f:
            for pos in range(0,len(slots),chunk_rows):
                local=slots[pos:pos+chunk_rows]
                raw=f.read(len(local)*width)
                val=np.frombuffer(raw,np.uint8).reshape(len(local),width)
                checksum.update(raw)
                valid=local>=0
                if valid.any():
                    if verify:
                        if not np.array_equal(view[local[valid]],val[valid]): raise ValueError("resident/index readback failed")
                    else:
                        view[local[valid]]=val[valid]
                if role=="main":
                    host,hostrows,skip_write=hosts[layer]
                    dest=hostrows[pos:pos+len(local)]
                    if verify:
                        if not np.array_equal(host[dest],val): raise ValueError("host backing readback failed")
                    elif not skip_write:
                        host[dest]=val
            if f.read(1) or checksum.hexdigest()!=expected: raise ValueError("bad SSD source payload")


class MiniMaxSSDWaveConnector(KVConnectorBase_V1,SupportsHMA):
    populates_hisparse_resident_cache=True

    def __init__(self,vllm_config,role,kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        from benchmarks.vllm_hma_geometry import geometry
        is_v4=geometry(vllm_config.model_config.hf_text_config).family=="dsv4"
        self.resident_v4=is_v4 and vllm_config.attention_config.hisparse_config is None
        if is_v4:
            from benchmarks.vllm_dsv4_pd import check_receiver
            check_receiver(vllm_config)
        self.entries={}
        wave=json.loads(Path(os.environ["VLLM_HMA_SSD_WAVE"]).read_bytes())
        placements={row.get("import_placement","legacy-unrecorded") for row in wave}
        if len(placements)!=1 or not placements<={"auto","host-diagnostic","legacy-unrecorded"}:
            raise ValueError("inconsistent SSD wave import placement")
        self.import_placement=placements.pop()
        staged={row.get("staged_admission",False) for row in wave}
        if len(staged)!=1:
            raise ValueError("inconsistent staged SSD admission mode")
        self.staged_admission=staged.pop()
        if self.staged_admission and (is_v4 or self.import_placement!="auto"):
            raise ValueError("staged SSD admission requires native automatic HiSparse")
        if self.import_placement=="host-diagnostic" and self.resident_v4:
            raise ValueError("forced host import requires native HiSparse")
        if not self.resident_v4 and vllm_config.attention_config.hisparse_config is None:
            raise ValueError("SSD HMA wave requires native HiSparse")
        for row in wave:
            root=Path(row["capture"])
            ident=Identity(**json.loads((root/"rank-0/receipt.json").read_bytes())["identity"])
            ident.validate()
            tp=row.get("tp",8)
            if ident.tp!=tp or ((is_v4 or tp==4 or self.staged_admission) and vllm_config.parallel_config.tensor_parallel_size!=tp):
                raise ValueError("wave and native P/D tensor-parallel sizes differ")
            if ident.input_ids_sha256!=row["sha"] or ident.first_token!=row["first"]: raise ValueError("invalid wave entry")
            self.entries[row["sha"]]=(root,ident)
        self.pending=[]
        self.assigned={}
        self.ready=set()
        self.failed=set()
        self.seen=set()
        self.invalid=False

    def get_num_new_matched_tokens(self,request,num_computed_tokens):
        ids=request.prompt_token_ids
        key=ids_hash(ids[:-1])
        entry=self.entries.get(key)
        if not entry or num_computed_tokens or ids[-1]!=entry[1].first_token:
            raise ValueError("unrecognized request or local prefix reuse")
        if os.environ.get("VLLM_HMA_PERSISTENT_WAVE")=="1":
            from benchmarks.vllm_persistent_wave_runtime import check_offer
            check_offer(request.request_id,key)
        request.hisparse_host_import=not self.resident_v4 and self.import_placement!="auto"
        staged=getattr(self,"staged_admission",False)
        request._ssd_wave_auto_import=not staged and not self.resident_v4 and self.import_placement=="auto"
        if staged:
            request._ssd_staged_input_sha256=entry[1].input_ids_sha256
        self.assigned[request.request_id]=entry[1].input_ids_sha256
        return len(ids)-1,True

    def update_state_after_alloc(self,request,blocks,num_external_tokens):
        if num_external_tokens==0: return
        key=self.assigned[request.request_id]
        host=request.hisparse_host_import
        pending=request.hisparse_host_import_pending
        if (num_external_tokens!=self.entries[key][1].prompt_tokens or host!=pending
                or self.resident_v4 and host
                or not self.resident_v4 and self.import_placement!="auto" and not host):
            raise ValueError("native SSD import allocation differs from its placement policy")
        path="native-host" if host else "native-resident"
        self.pending.append((request.request_id,key,blocks.get_block_ids(),path))

    def build_connector_meta(self,scheduler_output):
        items,self.pending=self.pending,[]
        return Imports(items)

    def register_kv_caches(self,kv_caches):
        self.caches=kv_caches
        if os.environ.get("VLLM_HMA_PERSISTENT_WAVE")=="1":
            from benchmarks import vllm_persistent_wave_runtime
            vllm_persistent_wave_runtime.WORKER_CONNECTOR=self
        output=os.environ.get("VLLM_HMA_SOURCE_LAYOUT_OUT")
        if output and dist.get_world_size()==8:
            from benchmarks.vllm_layer_pd import export_source_layout
            from vllm.distributed import get_tensor_model_parallel_rank
            rank=dist.get_rank()
            if rank!=get_tensor_model_parallel_rank():
                raise ValueError("wrong native TP8 witness rank")
            identities={identity.runtime_layout_sha256:identity for _,identity in self.entries.values()}
            if len(identities)!=1:
                raise ValueError("source witness requires one sealed TP8 HMA layout")
            export_source_layout(WORKER,self.caches,next(iter(identities.values())),rank,
                                 Path(output).with_name(f"source-layout-rank-{rank}.json"))
        elif output and dist.get_rank()==0:
            from benchmarks.vllm_minimax_resident_pd import export_source_layout
            expected={identity.runtime_layout_sha256 for _,identity in self.entries.values()}
            if len(expected)!=1:
                raise ValueError("source witness requires one sealed TP4 HMA layout")
            export_source_layout(WORKER,self.caches,output,expected.pop())

    def start_load_kv(self,forward_context,**kwargs):
        rank=dist.get_rank()
        world_size=dist.get_world_size()
        for rid,key,blocks,placement_path in self._get_connector_metadata().items:
            root,ident=self.entries[key]
            error=None
            host_only=0
            abi={}
            indexer_digest=None
            resident_backing=None
            for verify in (False,True):
                try:
                    if self.invalid or rid in self.seen or world_size!=ident.tp: raise ValueError("invalid wave")
                    geom=live(WORKER)
                    if geom.family=="minimax" and (ident.tp==4 or self.staged_admission
                                                   or os.environ.get("VLLM_HMA_CONTINUOUS_D")=="1"):
                        from vllm.distributed import get_tensor_model_parallel_rank
                        if get_tensor_model_parallel_rank()!=rank:
                            raise ValueError("MiniMax source rank differs from native TP rank")
                    if geom.family in ("glm51","glm53"):
                        from benchmarks.vllm_glm_indexer_sm80 import evidence
                        from vllm.distributed import get_tensor_model_parallel_rank
                        if get_tensor_model_parallel_rank()!=rank:
                            raise ValueError("GLM SSD import rank differs from source TP rank")
                        indexer_digest = evidence()
                        if indexer_digest != (root/f"indexer-rank-{rank}.sha256").read_text():
                            raise ValueError("GLM P/D loaded different indexer kernels")
                    if geom.family=="dsv4":
                        from benchmarks import vllm_dsv4_pd as v4
                        if not verify:
                            from benchmarks.vllm_dsv4_abi import worker_evidence
                            abi=worker_evidence()
                            regions,hosts,layout=v4.native(WORKER,self.caches,ident.prompt_tokens,blocks=blocks)
                            if layout!=ident.runtime_layout_sha256: raise ValueError("V4 model cache layout differs")
                            host_only=sum(sum(x<0 for x in regions[f"main-{i}"][1]) for i in hosts)
                        v4.restore(root/f"rank-{rank}",ident,regions,hosts,rank,verify)
                    elif not verify:
                        regions,hosts=mapped_regions(WORKER,self.caches,blocks,ident)
                        host_only=sum(int(np.sum(slots<0)) for (kind,_),(_,slots) in regions.items() if kind=="main")
                    if placement_path=="native-resident" and host_only:
                        raise ValueError("resident SSD allocation is missing resident rows")
                    if geom.family!="dsv4": transfer(root/f"rank-{rank}",ident,regions,hosts,rank,verify,geom)
                    if (verify and os.environ.get(VERIFIED_RESIDENT_BACKING_ENV)=="1"
                            and self.staged_admission and self.import_placement=="auto"
                            and placement_path=="native-resident" and geom.family=="minimax"
                            and ident.tp==world_size==4):
                        adapter=transfer.__module__
                        if (mapped_regions.__module__!=adapter or adapter not in (
                                "benchmarks.vllm_dynamic_pd","benchmarks.vllm_compact_hybrid_pd")):
                            raise ValueError("verified resident backing requires a dynamic or compact MiniMax adapter")
                        resident_backing=verified_resident_host_backing(blocks,hosts,ident.prompt_tokens)
                except Exception as exc: error=f"{type(exc).__name__}: {exc}"
                votes=[None]*world_size
                dist.all_gather_object(votes,error)
                if any(v is not None for v in votes):
                    error=str(votes)
                    break
            self.seen.add(rid)
            name=digest(rid.encode())[:20]
            dest=Path(os.environ["VLLM_HMA_SSD_D_OUT"])/f"import-{name}-{rank}.json"
            with dest.open("x") as f: json.dump(dict(rank=rank,key=key,first=ident.first_token,
                tokens=ident.prompt_tokens,host_only_layer_rows=host_only,cache_mode="resident" if self.resident_v4 else "hybrid",c4_abi=abi,glm_indexer_sha256=indexer_digest,ok=error is None,error=error,
                import_placement=self.import_placement,placement_path=placement_path,
                native_hisparse_enabled=not self.resident_v4,
                **({"verified_resident_host_backing":resident_backing}
                   if error is None and resident_backing is not None else {}),
                **({"staged_admission":True} if self.staged_admission else {}),
                **({"world_size":world_size} if ident.tp==4 or self.staged_admission
                   or os.environ.get("VLLM_HMA_CONTINUOUS_D")=="1" else {})),f)
            if error:
                self.invalid=True
                self.failed.update(self.seen)
                self.ready.clear()
            else:
                if POST_ADMISSION_AUDIT is not None:
                    POST_ADMISSION_AUDIT.record_success(rid,key,root,ident,hosts,placement_path,rank)
                if self.staged_admission or os.environ.get("VLLM_HMA_CONTINUOUS_D")=="1":
                    WAVE_READBACKS[rid]=ident.prompt_tokens
                self.ready.add(rid)

    def get_transfer_results(self,finished_req_ids):
        result=KVConnectorTransferResults()
        if getattr(self,"staged_admission",False):
            from benchmarks.vllm_hma_admission_boundary import drain_worker_receipts
            return drain_worker_receipts(self.ready,self.failed,result)
        if self.failed:
            result.failed_recving.update(self.failed)
            self.failed.clear()
        elif len(self.ready)==len(self.entries):
            result.finished_recving.update(self.ready)
            self.ready.clear()
        return result

    def wait_for_layer_load(self,layer_name): pass
    def save_kv_layer(self,*args,**kwargs): pass
    def wait_for_save(self): pass
    def request_finished_all_groups(self,request,block_ids): return False,None
