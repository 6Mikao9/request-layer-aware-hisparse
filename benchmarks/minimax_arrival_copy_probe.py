"""Opt-in CPU row geometry observer for a profiled arrival worker."""

from functools import wraps
from time import perf_counter_ns


MIN_RUNS = (128, 512, 2048)
ASYNC_RESTORE_RANGE = "hisparse_arrival_async_commit_restore"
ASYNC_RESTORE_SCOPE = "commit_restore_excluding_prior_async_cpu_main_copy"


def run_geometry(rows):
    """Count maximal ordered +1 runs in an already-validated CPU row vector."""
    if rows.device.type != "cpu" or rows.ndim != 1 or rows.numel() == 0:
        raise ValueError("copy geometry requires a nonempty CPU row vector")
    import torch

    if rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("copy geometry requires integer rows")
    count = rows.numel()
    cuts = torch.nonzero(rows[1:] != rows[:-1] + 1, as_tuple=True)[0].tolist()
    stops = [0, *(index + 1 for index in cuts), count]
    lengths = [stop - start for start, stop in zip(stops, stops[1:])]
    return dict(rows=count, runs=len(lengths), longest_run=max(lengths),
                rows_in_runs_at_least={str(size): sum(n for n in lengths if n >= size)
                                       for size in MIN_RUNS})


def wrap_restore(original, emit, *, clock=perf_counter_ns):
    """Wrap ArrivalCache.restore; emit aggregate records without exposing inputs.

    The supplied emitter runs after the timed restore. Install only in a
    diagnostic process and buffer the records there if write latency matters.
    """
    @wraps(original)
    def restore(cache, entry, rank, ids, main, pool, rows, index_rows, *, readback=True, cpu_ticket=None):
        kwargs = {} if cpu_ticket is None else {"cpu_ticket": cpu_ticket}
        # Never retrieve a GPU row vector or touch any KV page for this probe.
        if rows.device.type != "cpu" or main.k_buffer[0].device.type != "cpu":
            return original(cache, entry, rank, ids, main, pool, rows, index_rows, readback=readback, **kwargs)
        started = clock()
        result = original(cache, entry, rank, ids, main, pool, rows, index_rows, readback=readback, **kwargs)
        finished = clock()
        emit(dict(event="arrival_cpu_main_copy_probe", rank=rank, readback=readback,
                  start_ns=started, end_ns=finished, restore_host_wall_ns=finished - started,
                  timing_scope=(ASYNC_RESTORE_SCOPE if cpu_ticket is not None
                                else "whole_restore_including_gpu_enqueue_validation_and_optional_readback"),
                  **run_geometry(rows)))
        return result

    return restore
