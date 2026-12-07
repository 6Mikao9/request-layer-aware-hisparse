"""Per-transfer publication for the benchmark's pinned native overlap loop."""

from benchmarks.minimax_arrival_worker import agree, entry, require_overlap_loop, runtime_for


def release(s, items):
    if not items:
        return []
    import torch.distributed as dist

    worker = s._minimax_arrival
    queue = s.disagg_decode_transfer_queue
    try:
        if not worker.loop_verified:
            require_overlap_loop(s)
            worker.loop_verified = True
        rids = [q.rid for q in items]
        slots = [q.kv.req_pool_idx for q in items]
        if (len(set(rids)) != len(rids) or len(set(slots)) != len(slots)
                or any(rid not in worker.committed or rid in worker.released for rid in rids)):
            raise ValueError("foreign or repeated released import")
        rt = runtime_for(s)
        held = set() if rt is None else {id(q) for _, q in rt.kv.fills}
        for q in items:
            e = entry(q.rid)
            if q.kv.kv_committed_len != e["length"] or list(q.output_ids) != [e["first"]]:
                raise ValueError("native boundary publication differs")
            if s.enable_hisparse:
                c = s.hisparse_coordinator
                if (rt is None or id(q) not in held or c.device_buffer_size != 4096
                        or not c._skip_first_backup[q.kv.req_pool_idx]):
                    raise ValueError("arrival request has no native held fill")
                if e["qualification"] and not bool(
                        (c.req_device_buffer_tokens[:, q.kv.req_pool_idx, :4096] == -1).all()):
                    raise ValueError("qualification found populated historical hot slots")
        local = (True, rids)
    except Exception as error:
        local = (False, type(error).__name__)
    agree(queue.gloo_group, local, dist=dist)
    worker.released.update(rids)
    # The elastic controller's default held-fill path TP-votes on the FIFO
    # ready prefix and enqueues it after all ranks' fill events complete.
    return [] if s.enable_hisparse else items


def decoded(s, batch):
    if batch.forward_mode.is_decode():
        raise RuntimeError("arrival experiment entered the non-overlap loop")
