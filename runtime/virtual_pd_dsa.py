"""Same-TP CUDA DSA handoff at native PD's allocated, pre-admission boundary."""
import hashlib
import os
import tempfile
from pathlib import Path

import torch


def _identity(req, model_revision, rank, tp_size, first_token):
    ids = req.origin_input_ids
    if not ids or not model_revision or not req.rid or not 0 <= rank < tp_size or first_token < 0:
        raise ValueError("missing model, request, or TP identity")
    digest = hashlib.sha256(torch.tensor(ids, dtype=torch.int64).numpy().astype("<i8").tobytes()).hexdigest()
    return (1, model_revision, rank, tp_size, req.rid, len(ids), digest, first_token)


def _layout(pool):
    if pool.index_page_size * pool.index_kpool != pool.page_size or torch.version.hip:
        raise ValueError("requires unshuffled CUDA index layout and DCP=1")
    return (pool.start_layer, pool.layer_num, pool.page_size, pool.index_head_dim,
            pool.quant_block_size, pool.index_kpool, pool.kpool_use_compress,
            tuple(pool.skip_topk_layers), pool.kv_lora_rank, pool.qk_rope_head_dim, str(pool.dtype))


def _locations(table, slot, n):
    if not 0 <= slot < len(table) or n > table.shape[1]:
        raise ValueError("request table range")
    rows = table[slot, :n].detach().cpu().long()
    if rows.min() < 0 or rows.unique().numel() != n:
        raise ValueError("invalid or aliased request rows")
    return rows


def _parts(pool, slot, rows, main, main_rows):
    page, factor = pool.page_size, pool.index_kpool
    offset = torch.arange(len(rows)) % page
    if not torch.equal(rows % page, offset) or not torch.equal(rows // page, (rows[::page] // page).repeat_interleave(page)[:len(rows)]):
        raise ValueError("requires request-aligned contiguous logical pages")
    # Completed pooled windows have an index entry. An incomplete window lives in the request tail.
    pooled = rows[factor-1::factor] // factor
    pages, slots = pooled // pool.index_page_size, pooled % pool.index_page_size
    for i in range(pool.layer_num):
        yield (i, "mla"), main[i], (main_rows,)
        if pool.skip_topk_layers[i]:
            continue
        buf = pool.get_index_k_with_scale_buffer(pool.start_layer + i)
        width = pool.index_page_size * pool.index_head_dim
        if buf.dtype != torch.uint8 or buf.shape[1] != width + width // pool.quant_block_size * 4:
            raise ValueError("invalid packed index layout")
        for name, region in (("key", buf[:, :width]), ("scale", buf[:, width:])):
            yield (i, name), region.view(len(buf), pool.index_page_size, -1), (pages, slots)
        if pool.kpool_use_compress:
            for name, buffers in (("tail_k", pool._compress_tail_k), ("tail_score", pool._compress_tail_score)):
                yield (i, name), buffers[i], (torch.tensor([slot]),)


def _checked_parts(*args):
    parts = list(_parts(*args))
    for name, buf, idx in parts:
        for axis, loc in enumerate(idx):
            if loc.numel() and (int(loc.min()) < 0 or int(loc.max()) >= buf.shape[axis]):
                raise ValueError(f"{name} allocation out of range")
    return parts


def export_prefill(path, pool, req_pool, req, *, model_revision, rank, tp_size, first_token):
    """Call after completed prefill while the ordinary resident DSA pages are held."""
    if hasattr(pool, "full_to_hisparse_device_index_mapping"):
        raise ValueError("producer must own resident full MLA history")
    identity = _identity(req, model_revision, rank, tp_size, first_token)
    slot = req.kv.req_pool_idx
    rows = _locations(req_pool.req_to_token, slot, len(req.origin_input_ids))
    parts = _checked_parts(pool, slot, rows, pool.kv_buffer, rows)
    tensors = {key: buf[idx].detach().cpu().contiguous() for key, buf, idx in parts}
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = f.name
    try:
        torch.save(dict(identity=identity, layout=_layout(pool), tensors=tensors), temp)
        os.link(temp, path)
    finally:
        os.unlink(temp)


def import_preallocated(path, coordinator, req, *, model_revision, rank, tp_size, first_token):
    """Restore into native decode preallocation before the scheduler marks KV transfer complete."""
    identity = _identity(req, model_revision, rank, tp_size, first_token)
    pool, host = coordinator.mem_pool_device, coordinator.mem_pool_host
    if host.layout != "layer_first":
        raise ValueError("requires layer_first HiSparse MLA host pool")
    n, slot = len(req.origin_input_ids), req.kv.req_pool_idx
    if int(coordinator.req_to_host_pool_allocated_len[slot]) < n:
        raise ValueError("native PD host preallocation incomplete")
    rows = _locations(coordinator.req_to_token_pool.req_to_token, slot, n)
    host_rows = _locations(coordinator.req_to_host_pool, slot, n)
    parts = _checked_parts(pool, slot, rows, host.kv_buffer, host_rows)
    return _restore_parts(path, identity, pool, parts)


def import_resident(path, pool, req_pool, req, *, model_revision, rank, tp_size, first_token):
    """Restore D's allocated ordinary MLA rows at the same native PD commit boundary."""
    if hasattr(pool, "full_to_hisparse_device_index_mapping"):
        raise ValueError("requires ordinary resident DSA cache")
    identity = _identity(req, model_revision, rank, tp_size, first_token)
    slot = req.kv.req_pool_idx
    rows = _locations(req_pool.req_to_token, slot, len(req.origin_input_ids))
    parts = _checked_parts(pool, slot, rows, pool.kv_buffer, rows)
    return _restore_parts(path, identity, pool, parts)


def _restore_parts(path, identity, pool, parts):
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data["identity"] != identity or data["layout"] != _layout(pool):
        raise ValueError("request, TP shard, or DSA layout mismatch")
    saved = data["tensors"]
    if set(saved) != {key for key, _, _ in parts}:
        raise ValueError("incomplete DSA shard")
    for key, buf, idx in parts:
        value = saved[key]
        if value.shape != (len(idx[0]), *buf.shape[len(idx):]) or value.dtype != buf.dtype:
            raise ValueError(f"invalid {key} shape or dtype")
    for key, buf, idx in parts:
        buf[idx] = saved[key].to(buf.device)
    # Compare the exact stored bytes, including packed scales, NaNs and padding in a compression ring.
    # Keep transient readback bounded to one slice of one layer.
    verified=0
    for key,buf,idx in parts:
        for start in range(0,len(idx[0]),4096):
            where=tuple(axis[start:start+4096] for axis in idx)
            actual=buf[where].detach().cpu().contiguous().view(torch.uint8)
            expected=saved[key][start:start+4096].contiguous().view(torch.uint8)
            if not torch.equal(actual,expected):
                raise ValueError(f"DSA destination readback mismatch: {key}")
            verified+=actual.numel()
    return {"components":len(parts),"layers":pool.layer_num,"verified_bytes":verified}
