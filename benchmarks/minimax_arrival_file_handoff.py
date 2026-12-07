"""Pinned replacement for the benchmark's fake-transfer commit only."""

from benchmarks.minimax_arrival_worker import agree, digest, entry


def restore(root, m, rank, ids, hpool, ipool, hrows, irows):
    """Keep the pinned index-VMM import-row guard's native restore seam."""
    cache, request, readback, *tickets = m
    if len(tickets) > 1:
        raise ValueError("unexpected CPU import tickets")
    kwargs = {} if not tickets else {"cpu_ticket": tickets[0]}
    return cache.restore(request, rank, ids, hpool, ipool, hrows, irows, readback=readback, **kwargs)


def commit(queue, dreq):
    import torch
    import torch.distributed as dist

    s, q, rank = queue.scheduler, dreq.req, queue.tp_rank
    worker = s._minimax_arrival
    try:
        e = entry(q.rid)
        ids = list(q.origin_input_ids)
        n, slot = len(ids), q.kv.req_pool_idx
        if (q.rid in worker.committed or not queue.spec_algorithm.is_none() or dreq.is_rebootstrap
                or q.output_ids or q.return_sampling_mask
                or (q.return_logprob and q.logprob.top_logprobs_num)
                or not q.kv.kv_allocated_len == q.kv.kv_committed_len == n == e["length"]):
            raise ValueError("arrival requires a fresh native request allocation")
        readback = e["qualification"]
        if not readback and not worker.qualified:
            raise ValueError("timed import attempted before all-source qualification")
        if s.enable_hisparse:
            c = s.hisparse_coordinator
            if not (c.is_m3_hisparse and not c.skip_io
                    and c.device_buffer_size == 4096 and c.page_size == 128):
                raise ValueError("unexpected native MiniMax HiSparse receiver")
            pool = c.token_to_kv_pool_allocator.get_kvcache()
            if (sorted(pool.index_k_layer_id_mapping) != list(range(60))
                    or pool.index_kv_layer_id_mapping):
                raise ValueError("unexpected MiniMax index layout")
            main = c.mem_pool_host
            rows = c.req_to_host_pool[slot, :n].cpu()
            index_rows = c.req_to_token_pool.req_to_token[slot, :n]
        else:
            from benchmarks.minimax_resident import destination
            main, pool, rows = destination(s, q)
            index_rows = rows
        imports = getattr(worker, "cpu_imports", None)
        ticket = imports.claim(dreq) if imports is not None else None
        payload = (worker.cache, e, readback) if ticket is None else (worker.cache, e, readback, ticket)
        first, logprob = restore(None, payload, rank, ids, main, pool, rows,
                                 index_rows)
        if first != e["first"]:
            raise ValueError("different sealed boundary token")
        # Only the current import stream's writes need completion at the
        # synchronous native commit boundary. Do not sync the forward stream.
        complete = torch.cuda.Event()
        complete.record()
        complete.synchronize()
        # Fallible I/O belongs before the TP vote. This receipt is only local
        # preparation; native publication occurs after a successful shared vote.
        worker.emit("commit_prepared", rid_sha256=digest(q.rid.encode()),
                    readback_layers=60 if readback else 0)
        local = (True, q.rid, e["sha"], first, logprob, readback)
    except Exception as error:
        imports = getattr(worker, "cpu_imports", None)
        if imports is not None:
            try:
                imports.settle_request(q)
            except Exception as cleanup_error:
                # Cleanup joins the original CPU lease before reporting an
                # ownership error; still take the same failure vote on all TP ranks.
                error = cleanup_error
        local = (False, type(error).__name__)
    agree(queue.gloo_group, local, dist=dist)
    worker.committed.add(q.rid)
    if readback:
        worker.verified.add(e["source_rid"])
    return first, logprob
