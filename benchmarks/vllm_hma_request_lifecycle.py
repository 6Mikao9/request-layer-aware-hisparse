"""Reset persistent hot slots for new/restarted owners, never for row backup.

The fixed upstream connector uses recycled host-block invalidation. The local
MiniMax adapter additionally clears a request row on reuse; its row_mirrors
predicate also fired on every decode step. These explicit scheduler lifecycle
IDs replace that predicate, retaining block/write invalidation unchanged.
"""


def reset_ids(scheduler_output):
    return tuple(sorted({row.req_id for row in scheduler_output.scheduled_new_reqs}
                        | set(scheduler_output.scheduled_cached_reqs.resumed_req_ids)))


def reset_new_owners(worker, metadata, state_indices, request_ids):
    pending = getattr(worker, "_hma_pending_state_resets", None)
    if pending is None:
        pending = worker._hma_pending_state_resets = set()
    pending.difference_update(metadata.state_finished_ids)
    pending.update(metadata.state_reset_ids)
    if not pending or state_indices is None or request_ids is None:
        return
    if len(set(request_ids)) != len(request_ids) or state_indices.numel() < len(request_ids):
        raise ValueError("native request IDs do not match persistent state mapping")
    positions = [i for i, rid in enumerate(request_ids) if rid in pending]
    if not positions:
        return
    # Request order is CPU metadata. Only admissions/restarts allocate this tiny
    # selector; continuing decode performs no tensor operation or D2H read here.
    import torch
    select = torch.tensor(positions, dtype=torch.long, device=state_indices.device)
    rows = state_indices.index_select(0, select)
    for runtime in worker.leader_runtimes:
        runtime.reset_request_state_indices(rows)
    pending.difference_update(request_ids[i] for i in positions)
