"""DSV4 request-scoped part of a file handoff; SWA/page/HiSparse history is separate."""
import torch


def _region_views(pool, req_slot, seq_len):
    # Use the native PD index selection: online C128 and the raw-token ring
    # have different transfer units and may select multiple items.
    indices = torch.as_tensor(pool.request_state_transfer_indices(req_slot,seq_len),dtype=torch.long).flatten()
    ptrs, sizes, item_sizes = pool.get_request_state_buf_infos()
    states = [(i,p) for i,p in enumerate(pool.compress_state_pools) if p is not None and p.request_scoped]
    if len(states) != len(ptrs) or not states or len(ptrs)!=len(item_sizes) or len(sizes)!=len(ptrs):
        raise ValueError("incomplete request-scoped region registration")
    if indices.numel() == 0 or indices.min()<0 or indices.unique().numel()!=indices.numel():
        raise ValueError("invalid request state transfer indices")
    for (i,state),ptr,size,width in zip(states,ptrs,sizes,item_sizes):
        t = state.kv_score_buffer.kv_score
        if t.data_ptr()!=ptr or t.nbytes!=size or width<=0 or size%width or not t.is_contiguous():
            raise ValueError("native request state buffer differs from registered region")
        items=t.view(torch.uint8).view(-1,width)
        if indices.max()>=len(items):
            raise ValueError("native request state item out of bounds")
        key=(i,state.ratio,state.online,state.ring_size,str(t.dtype),width)
        yield key,items,indices.to(t.device)


def capture_request_state(pool, req_slot, seq_len):
    return {key:t[idx].cpu().clone() for key,t,idx in _region_views(pool,req_slot,seq_len)}


def restore_request_state(pool, req_slot, seq_len, payload):
    regions=list(_region_views(pool,req_slot,seq_len))
    if set(payload)!={key for key,_,_ in regions}:
        raise ValueError("request state layouts differ")
    for key,t,idx in regions:
        buf=payload[key]
        if buf.dtype!=torch.uint8 or buf.shape!=(idx.numel(),t.shape[1]):
            raise ValueError("request state size or type mismatch")
    for key,t,idx in regions:
        t[idx]=payload[key].to(t.device)
