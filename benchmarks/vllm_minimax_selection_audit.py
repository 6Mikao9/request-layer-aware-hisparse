"""Opt-in Graph-internal pre-resolve snapshots; never a clean timing path.

The MiniMax TopK buffer is shared across layers. Reading it after a forward is
not sufficient. Copies here execute immediately before each layer's resolver,
including on Graph replay. Raw logical positions stay in the private run folder.
"""
from functools import wraps
from hashlib import sha256
import numpy as np

ENV = "VLLM_HMA_SELECTION_AUDIT"


def classify(a, actual_batch, *, host_page_rows=128, null_block=0):
    """Independent pre-state accounting in logical 128-token page units."""
    out = []
    for row in range(actual_batch):
        owner = int(a['owners'][row])
        state = int(a['state_indices'][owner])
        if owner < 0 or state < 0:
            raise ValueError('active selection has no persistent request state')
        seq = int(a['seq_lens'][owner])
        topk = a['logical'][row].astype(np.int64)
        keys = set(map(int, a['pre_keys'][state])) - {-1}
        resident = hot = miss = padding = invalid = duplicate = 0
        seen = set()
        for block in topk:
            block = int(block)
            if block == -1:
                padding += 1
                continue
            if block < 0 or block * 128 >= seq or block >= a['source_table'].shape[1]:
                invalid += 1
                continue
            duplicate += block in seen
            seen.add(block)
            rp = int(a['resident_table'][owner, block])
            hp = int(a['source_table'][owner, block])
            if rp != null_block and rp >= 0:
                resident += 1
            elif hp < 0:
                invalid += 1
            elif hp * host_page_rows in keys:
                hot += 1
            else:
                miss += 1
        out.append(dict(owner=owner, state=state, seq_len=seq,
                        selected=resident+hot+miss, resident=resident, hot=hot, miss=miss,
                        padding=padding, invalid=invalid, duplicate=duplicate,
                        newest_block_selected=(seq-1)//128 in seen,
                        selection_sha256=sha256(np.sort(topk).tobytes()).hexdigest()))
    return out


def install(runtime_cls=None, attention_cls=None, context=None):
    import torch
    if runtime_cls is None:
        from vllm.v1.hisparse.runtime import HiSparseRuntime
        from vllm.models.minimax_m3.common.sparse_attention import MiniMaxM3SparseTritonImpl
        from vllm.forward_context import get_forward_context
        runtime_cls, attention_cls, context = HiSparseRuntime, MiniMaxM3SparseTritonImpl, get_forward_context
    original = runtime_cls._resolve_residency
    if getattr(original, '_selection_audit', False):
        return
    forward = attention_cls.forward

    @wraps(forward)
    def attention(self, layer, *args, **kwargs):
        md = context().attn_metadata
        cache = getattr(layer, 'hisparse_cache', None)
        if cache is not None and isinstance(md, dict):
            cache.runtime._selection_live_seq_lens = md[layer.layer_name].seq_lens
        return forward(self, layer, *args, **kwargs)

    @wraps(original)
    def resolve(self, **kw):
        topk = kw['topk_indices']
        resident = kw['resident']
        rows = kw['shared_rows']
        if self.logical_block_size != 128 or rows.start != 0 or resident is None:
            raise ValueError('selection audit requires non-speculative MiniMax logical-128')
        src = dict(logical=topk, owners=kw['req_id_per_token'][:topk.shape[0]],
                   state_indices=self.request_state_indices,
                   pre_keys=self.index_group.device_global_indices,
                   source_table=kw['block_table'], resident_table=resident.block_table,
                   seq_lens=self._selection_live_seq_lens)
        bank = getattr(self, '_selection_snapshots', None)
        if bank is None:
            bank = self._selection_snapshots = {}
        key = topk.shape[0]
        if key not in bank:
            bank[key] = {name: torch.empty_like(value) for name, value in src.items()}
        saved = bank[key]
        for name, value in src.items():
            if saved[name].shape != value.shape or saved[name].dtype != value.dtype:
                raise ValueError('selection audit shape changed within a Graph bucket')
            saved[name].copy_(value)
        return original(self, **kw)

    resolve._selection_audit = True
    attention_cls.forward = attention
    runtime_cls._resolve_residency = resolve


def summarize(plan, actual_batch, *, previous=None):
    bank = getattr(plan.runtime, '_selection_snapshots', {})
    if actual_batch not in bank:
        raise ValueError('no in-Graph pre-resolve selection snapshot for actual batch')
    a = {k: v.detach().cpu().numpy() for k, v in bank[actual_batch].items()}
    width = plan.runtime.hot.cache.shape[-1]
    host_rows = plan.runtime.host_cache.shape[1] // width
    rows = classify(a, actual_batch, host_page_rows=host_rows)
    counts = plan.counts[:actual_batch].detach().cpu().numpy()
    mismatch = [i for i, row in enumerate(rows) if row['miss'] != int(counts[i])]
    changes = None
    if previous is not None and previous['logical'].shape == a['logical'].shape:
        changes = sum(not np.array_equal(np.sort(a['logical'][i]), np.sort(previous['logical'][i]))
                      for i in range(actual_batch))
    summary = dict(requests=rows, predicted_swap_blocks=sum(r['miss'] for r in rows),
                   actual_swap_blocks=int(counts.sum()), count_mismatch_rows=mismatch,
                   changed_request_selections_since_previous_sample=changes,
                   resident_blocks=sum(r['resident'] for r in rows),
                   hot_hit_blocks=sum(r['hot'] for r in rows),
                   invalid_selections=sum(r['invalid'] for r in rows),
                   duplicate_selections=sum(r['duplicate'] for r in rows),
                   private_snapshot_bytes=sum(v.nbytes for v in a.values()))
    return summary, a
