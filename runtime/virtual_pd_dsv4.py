"""DSV4-Flash CUDA virtual PD for the stage-local paged C4/C128 layout."""

import os
from pathlib import Path
import tempfile

import torch

from .virtual_pd_dsv4_state import _region_views


def _pages(slots, width, *, minimum_page=1):
    slots = torch.as_tensor(slots).detach().cpu().long().flatten()
    if width <= 0:
        raise ValueError("invalid PD page size")
    first = slots[::width]
    if (
        len(first)
        and int(first.min()) < minimum_page * width
        or first.unique().numel() != len(first)
        or not torch.equal(
            first.repeat_interleave(width)[: len(slots)]
            + torch.arange(len(slots)) % width,
            slots,
        )
        or bool((first % width).any())
    ):
        raise ValueError("missing, aliased or non-aligned native PD pages")
    return first // width


def _registered(items, infos):
    ptrs, sizes, widths = infos
    if len(ptrs) != len(items) or len(sizes) != len(items) or len(widths) != len(items):
        raise ValueError("incomplete registered DSV4 PD list")
    for (key, t, index), ptr, size, width in zip(items, ptrs, sizes, widths):
        if (
            not t.is_contiguous()
            or t.data_ptr() != ptr
            or t.nbytes != size
            or width <= 0
            or size % width
        ):
            raise ValueError(f"registered DSV4 region geometry differs: {key}")
        view = t.view(torch.uint8).view(-1, width)
        if len(index) and (int(index.min()) < 0 or int(index.max()) >= len(view)):
            raise ValueError(f"DSV4 page exceeds registered region: {key}")
        yield key, view, index.to(view.device)


def regions(scheduler, req):
    alloc = scheduler.token_to_kv_pool_allocator
    pool = alloc.get_kvcache()
    real_layers = getattr(
        getattr(scheduler, "model_config", None),
        "num_hidden_layers",
        len(pool.compression_ratios),
    )
    ratios = pool.compression_ratios[:real_layers]
    if (
        pool._unified_kv
        or pool.request_window is not None
        or pool.uniform_fp8
        or pool._stage_start != 0
        or pool._stage_end != real_layers
        or set(pool.kv_pools) != {4, 128}
        or 4 not in pool.index_pools
        or set(pool.index_pools) - {4, 128}
        or set(ratios) - {0, 4, 128}
        or pool.swa_page_size != alloc.page_size
        or alloc.page_size != pool.page_size
    ):
        raise ValueError(
            "requires same-TP full-stage CUDA paged SWA/C4/C128 Flash layout"
        )
    n = len(req.origin_input_ids)
    slot = int(req.kv.req_pool_idx)
    table = scheduler.req_to_token_pool.req_to_token
    if slot < 0 or slot >= len(table) or not 0 < n <= table.shape[1]:
        raise ValueError("invalid DSV4 request allocation")
    logical = table[slot, :n]
    page = pool.page_size
    full = _pages(logical, page)
    # Match native sender and receiver tail floor (state shares the SWA page ID).
    window = scheduler.sliding_window_size
    if window != pool.sliding_window or window <= 0:
        raise ValueError("incompatible scheduler SWA window")
    start = max(0, n - window) // page * page
    swa = _pages(alloc.translate_swa_indices_for_transfer(logical[start:]), page)
    coord = scheduler.hisparse_coordinator
    host = coord.mem_pool_host if coord is not None else None
    c4_on_host = []
    if host is not None:
        if (
            not coord.is_dsv4_hisparse
            or coord.compress_ratio != 4
            or coord.host_token_len(n) != n // 4
        ):
            raise ValueError("wrong HiSparse compressed host geometry")
        host_pages = _pages(
            coord.req_to_host_pool[slot, : n // 4], page // 4, minimum_page=0
        )
        if (
            len(host.data_refs) != len(pool.kv_pools[4].kv_buffer)
            or host.layout != "layer_first"
        ):
            raise ValueError("host C4 layer registration mismatch")
        c4_on_host = list(
            _registered(
                [
                    (("kv", 4, i), buf, host_pages)
                    for i, buf in enumerate(host.data_refs)
                ],
                host.get_contiguous_buf_infos(),
            )
        )
    main = []
    for ratio, sub in pool.kv_pools.items():
        indices = full[: (n // ratio + page // ratio - 1) // (page // ratio)]
        layers = [i for i, r in enumerate(ratios) if r == ratio]
        if sub is None or len(sub.kv_buffer) != len(layers):
            raise ValueError("incomplete native compressor layer coverage")
        for i, buf in enumerate(sub.kv_buffer):
            main.append((("kv", ratio, i), buf, indices))
        idx = pool.index_pools.get(ratio)
        if idx is not None:
            bufs = idx.contiguous_page_row_buffers()
            if len(bufs) not in (len(layers), 2 * len(layers)):
                raise ValueError("index key/scale region count differs")
            for i, buf in enumerate(bufs):
                main.append((("index", ratio, i), buf, indices))
    # C4 hot buffers on D can be smaller than the full logical pool. Check their
    # registration using an empty address vector, then use the allocated host pages.
    checked = [
        (key, buf, index[:0] if host is not None and key[:2] == ("kv", 4) else index)
        for key, buf, index in main
    ]
    for key, buf, index in _registered(checked, pool.get_contiguous_buf_infos()):
        if host is not None and key[:2] == ("kv", 4):
            _, hbuf, hidx = c4_on_host[key[2]]
            if hbuf.shape[1] != buf.shape[1]:
                raise ValueError("C4 host page width differs")
            yield key, hbuf, hidx
        else:
            yield key, buf, index
    states = [(("swa", i), t, swa) for i, t in enumerate(pool.swa_kv_pool.kv_buffer)]
    for label, pools in (
        ("rolling-kv", pool.compress_state_pools),
        ("rolling-index", pool.indexer_compress_state_pools),
    ):
        for i, state in enumerate(pools):
            if state is not None and not state.request_scoped:
                states.append(
                    (
                        (label, i, state.ratio, state.ring_size),
                        state.kv_score_buffer.kv_score,
                        swa,
                    )
                )
    yield from _registered(states, pool.get_state_buf_infos())
    if pool.get_request_state_buf_infos()[0]:
        for key, t, index in _region_views(pool, slot, n):
            yield ("request-state", *key), t, index
    if pool.get_swa_valid_from_buf_infos()[0]:
        yield from _registered(
            [(("request-row",), pool.swa_valid_from, torch.tensor([slot]))],
            pool.get_swa_valid_from_buf_infos(),
        )


def _schema(scheduler):
    p = scheduler.token_to_kv_pool_allocator.get_kvcache()
    return (
        tuple(p.compression_ratios[: p._stage_end]),
        p.page_size,
        p.swa_page_size,
        p.sliding_window,
        tuple((r, str(k.kv_layout)) for r, k in p.kv_pools.items()),
        str(p.dtype),
    )


def transfer_rank(scheduler, req, path, identity, *, load):
    rr = list(regions(scheduler, req))
    schema = _schema(scheduler)
    if len(set(k for k, _, _ in rr)) != len(rr):
        raise ValueError("duplicate DSV4 region")
    if load:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data["identity"] != identity
            or data["schema"] != schema
            or set(data["rows"]) != {k for k, _, _ in rr}
        ):
            raise ValueError("different DSV4 identity or physical layout")
        for k, t, idx in rr:
            saved = data["rows"][k]
            if saved.dtype != torch.uint8 or saved.shape != (len(idx), t.shape[1]):
                raise ValueError(f"incompatible page transfer: {k}")
        for k, t, idx in rr:
            saved = data["rows"][k]
            for start in range(0, len(idx), 64):
                ix = idx[start : start + 64]
                t.index_copy_(0, ix, saved[start : start + 64].to(t.device))
                if not torch.equal(
                    t.index_select(0, ix).cpu(), saved[start : start + 64]
                ):
                    raise ValueError(f"DSV4 readback mismatch: {k}")
    else:
        if scheduler.hisparse_coordinator is not None:
            raise ValueError("DSV4 producer requires fully resident native history")
        data = dict(
            identity=identity,
            schema=schema,
            rows={k: t.index_select(0, idx).cpu() for k, t, idx in rr},
        )
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(data, tmp)
            os.link(tmp, path)
        finally:
            tmp.unlink()
    return len(rr)
