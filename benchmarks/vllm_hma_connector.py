"""Synchronous r29 B1 SSD receiver. P and D use the same verified TP8 checkpoint."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import _get_hisparse_cache

from benchmarks.vllm_hma_ssd import Identity, NativeRows, restore
from benchmarks.vllm_hma_producer import ids_hash, registered_rows


CURRENT_WORKER = None


@dataclass
class Load(KVConnectorMetadata):
    rid: str | None


class MiniMaxSSDConnector(KVConnectorBase_V1, SupportsHMA):
    populates_hisparse_resident_cache = True

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config,role,kv_cache_config)
        self.root = Path(os.environ["VLLM_HMA_SSD_RESTORE"])
        complete = json.loads((self.root/"complete.json").read_bytes())
        self.ident = Identity(**json.loads((self.root/"rank-0/receipt.json").read_bytes())["identity"])
        self.ident.validate()
        if complete["first_token"] != self.ident.first_token or complete["tp"] != 8:
            raise ValueError("missing TP8 capture completion")
        self.pending = None
        self.loaded_metadata = None
        self.loaded_rid = None

    def register_kv_caches(self,kv_caches):
        self.caches = kv_caches

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        ids = request.prompt_token_ids
        if (num_computed_tokens or len(ids)!=self.ident.prompt_tokens+1 or ids[-1]!=self.ident.first_token
                or ids_hash(ids[:-1])!=self.ident.input_ids_sha256):
            raise ValueError("dedicated receiver expects captured prompt plus its sampled boundary and no local hit")
        return self.ident.prompt_tokens,False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens != self.ident.prompt_tokens or self.pending is not None or request.hisparse_host_import:
            raise ValueError("requires one fresh resident allocation covering the imported prefix")
        self.pending=request.request_id

    def build_connector_meta(self,scheduler_output):
        rid=self.pending
        if rid:
            new=scheduler_output.scheduled_new_reqs
            if (len(new)!=1 or new[0].req_id!=rid or new[0].num_computed_tokens!=self.ident.prompt_tokens
                    or scheduler_output.num_scheduled_tokens.get(rid)!=1):
                raise ValueError("would recompute prefill or skip boundary token")
        self.pending=None
        return Load(rid)

    def start_load_kv(self,forward_context,**kwargs):
        meta=self._get_connector_metadata()
        rid=meta.rid
        if rid is None:
            return
        w=CURRENT_WORKER
        if w is None or dist.get_world_size()!=8:
            raise ValueError("missing r29 TP8 V2 worker")
        composed=w.kv_connector.kv_connector
        components=getattr(composed,"_connectors",())
        if (len(components)!=2 or components[0] is not self
                or type(components[1]).__name__!="HiSparseConnector" or components[1].connector_worker is None):
            raise ValueError("expected native worker composition [SSD, HiSparseConnector]")
        idx=w.req_states.req_id_to_index[rid]
        request_ids=kwargs.get("request_ids")
        indices=kwargs.get("request_state_indices")
        if request_ids!=[rid] or indices is None or indices.numel()<1 or int(indices[0].item())!=idx:
            raise ValueError("forward metadata does not identify the fresh B1 request")
        if self.loaded_metadata is meta:
            return
        if self.loaded_rid is not None:
            raise ValueError("unexpected repeated admission in dedicated single-request receiver")
        n=self.ident.prompt_tokens
        rows,layout=registered_rows(w,self.caches,idx,n)
        if layout!=self.ident.runtime_layout_sha256:
            raise ValueError("different registered native KV layout")
        rank=dist.get_rank()
        restore(self.root,self.ident,rank,rows)
        groups=w.kv_cache_config.kv_cache_groups
        sources=[(i,g) for i,g in enumerate(groups) if g.role.value=="hisparse_source"]
        if len(sources)!=1:
            raise ValueError("unexpected source group count")
        gi,g=sources[0]
        # Use kernel-block IDs as stored in the native V2 worker's expanded table.
        size=w.block_tables.kernel_block_sizes[gi]
        pages=w.block_tables.block_tables[gi].gpu[idx,:int(w.block_tables.num_blocks.np[gi,idx])].tolist()
        from benchmarks.vllm_hma_producer import physical_rows
        import re
        import numpy as np
        layers = set()
        for name in g.layer_names:
            layer=int(re.search(r"(?:^|\.)layers\.(\d+)\.",name)[1])
            if layer in layers:
                raise ValueError("duplicate HMA host layer")
            layers.add(layer)
            main, src = rows["main",layer]
            handle=_get_hisparse_cache(w.compilation_config.static_forward_context,name)
            host=NativeRows(handle.runtime.host_cache,main.shape[1])
            dst=physical_rows(pages,n,size,w.block_tables.blocks_per_kv_block[gi],host.shape[0]//size)
            shared=handle.runtime.shared_host_region is not None
            from benchmarks.vllm_minimax_host import writer
            if shared and not hasattr(handle.runtime.shared_host_region,"_minimax_owner"):
                raise ValueError("unsharded MiniMax HMA host pool")
            if writer(handle.runtime.shared_host_region,rank):
                for pos in range(0,n,512):
                    host[dst[pos:pos+512]]=main[src[pos:pos+512]]
            if shared:
                dist.barrier()
            for pos in range(0,n,512):
                if not np.array_equal(host[dst[pos:pos+512]],main[src[pos:pos+512]]):
                    raise ValueError("native HMA host readback differs from resident rows")
        if layers != set(range(60)):
            raise ValueError("incomplete HMA host readback")
        dist.barrier()
        self.loaded_metadata=meta
        self.loaded_rid=rid
        with (Path(os.environ["VLLM_HMA_SSD_D_OUT"])/f"loaded-rank-{rank}.json").open("x") as f:
            json.dump(dict(loaded_prompt_tokens=n,scheduled_tokens=1,first_token=self.ident.first_token,
                           resident_and_index_regions=120),f)

    def wait_for_layer_load(self,layer_name): pass
    def save_kv_layer(self,*args,**kwargs): pass
    def wait_for_save(self): pass
    def request_finished_all_groups(self,request,block_ids): return False,None
