from types import SimpleNamespace as NS
import numpy as np
import torch
from benchmarks.vllm_minimax_selection_audit import classify, install


def test_prestate_accounting_distinguishes_resident_hot_miss_and_padding():
    a=dict(logical=np.array([[0,1,2,-1],[2,1,0,-1]]), owners=np.array([1,0]),
           state_indices=np.array([1,0]), pre_keys=np.array([[7*128,-1],[8*128,-1]]),
           source_table=np.array([[6,8,9],[5,7,11]]),
           resident_table=np.array([[0,0,12],[13,0,0]]), seq_lens=np.array([320,385]))
    r=classify(a,2)
    assert [(x['resident'],x['hot'],x['miss'],x['padding']) for x in r]==[(1,1,1,1),(1,1,1,1)]
    a['logical'][0,2]=4
    assert classify(a,2)[0]['invalid']==1


def test_snapshot_copies_before_resolve_and_uses_stable_storage():
    class Runtime:
        def _resolve_residency(self, **kw):
            self.index_group.device_global_indices.fill_(999)
            kw['topk_indices'].fill_(999)
    class Attention:
        def forward(self,layer,**kw):
            return layer.hisparse_cache.runtime._resolve_residency(**kw)
    rt=Runtime();rt.logical_block_size=128
    rt.request_state_indices=torch.tensor([0]);rt.index_group=NS(device_global_indices=torch.tensor([[128,-1]]))
    layer=NS(layer_name='x',hisparse_cache=NS(runtime=rt))
    ctx=NS(attn_metadata={'x':NS(seq_lens=torch.tensor([512]))})
    install(Runtime,Attention,lambda:ctx)
    original=Runtime._resolve_residency;install(Runtime,Attention,lambda:ctx)
    assert original is Runtime._resolve_residency
    kw=dict(topk_indices=torch.tensor([[1,2]]),resident=NS(block_table=torch.tensor([[0,0,0,0]])),
            shared_rows=slice(0,1),req_id_per_token=torch.tensor([0]),block_table=torch.tensor([[3,4,5,6]]))
    Attention().forward(layer,**kw)
    snap=rt._selection_snapshots[1];pointer=snap['logical'].data_ptr()
    assert snap['logical'].tolist()==[[1,2]] and snap['pre_keys'].tolist()==[[128,-1]]
    kw['topk_indices'].copy_(torch.tensor([[2,3]]));ctx.attn_metadata['x'].seq_lens+=1
    Attention().forward(layer,**kw)
    assert snap['logical'].data_ptr()==pointer and snap['logical'].tolist()==[[2,3]]
    assert snap['seq_lens'].tolist()==[513]
