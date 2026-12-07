"""Attribute Nsight GPU activity to exact MiniMax PD CUDA Graph replay ordinals."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from benchmarks.nsys_graph_summary import ACTIVITY, RUNTIME, TID_BITS, _columns
from benchmarks.nsys_layer_timeline import _length, _union
from benchmarks.pd_nsight_window import bounds


LABEL = re.compile(r"hisparse_pd/rank=(\d+)/step=(\d+)/B=(\d+)")
NATIVE_LABEL = re.compile(r"hisparse_pd_native/rank=(\d+)/dispatch=(\d+)/B=(\d+)/Dmin=(\d+)/Dmax=(\d+)")


def _require(db, table, *fields):
    columns = _columns(db, table)
    missing = set(fields) - columns
    if missing:
        raise ValueError(f"Nsight export lacks {table} columns {sorted(missing)}")
    return columns


def _ranges(db, first, last, tp_size, batch, native=None, *, label_pattern=None):
    columns = _require(db, "NVTX_EVENTS", "start", "end", "globalTid")
    if "text" in columns and "textId" in columns:
        label = "COALESCE(NULLIF(v.text, ''), n.value)"
    elif "textId" in columns:
        label = "n.value"
    elif "text" in columns:
        label = "v.text"
    else:
        raise ValueError("Nsight export lacks NVTX label text")
    join = "LEFT JOIN StringIds n ON v.textId=n.id" if "textId" in columns else ""
    rows = db.execute(f"SELECT {label}, v.start, v.end, v.globalTid FROM NVTX_EVENTS v {join}")
    selected, rank_threads = {}, {}
    pattern = label_pattern or (NATIVE_LABEL if native is not None else LABEL)
    for text, start, end, tid in rows:
        match = pattern.fullmatch(text or "")
        if match is None:
            continue
        rank, step, actual_batch, *depth = map(int, match.groups())
        if not first <= step <= last:
            continue
        key = rank, step
        if (not 0 <= rank < tp_size or actual_batch > batch or actual_batch < 1
                or (native is None and actual_batch != batch)):
            raise ValueError(f"unexpected NVTX rank or batch at {key}")
        if native is not None and (actual_batch, *depth) != native[key][:3]:
            raise ValueError(f"native NVTX B/D range differs from worker receipt at {key}")
        if key in selected or None in (start, end, tid) or end <= start or tid <= 0:
            raise ValueError(f"duplicate or incomplete NVTX range at {key}")
        if rank_threads.setdefault(rank, tid) != tid:
            raise ValueError(f"NVTX launch thread changed for rank {rank}")
        selected[key] = start, end, tid
    expected = {(rank, step) for rank in range(tp_size) for step in range(first, last + 1)}
    if expected != selected.keys():
        raise ValueError(f"missing NVTX rank and ordinal ranges: {sorted(expected - selected.keys())}")
    if len({tid >> TID_BITS for tid in rank_threads.values()}) != tp_size:
        raise ValueError("NVTX ranks do not map to distinct worker processes")
    for rank in range(tp_size):
        ranges = [selected[rank, step] for step in range(first, last + 1)]
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            raise ValueError(f"NVTX ranges overlap or are unordered for rank {rank}")
    return selected


def _runtime_calls(db, ranges, native=None):
    _require(db, RUNTIME, "start", "end", "globalTid", "correlationId", "nameId")
    calls, counts = defaultdict(list), defaultdict(int)
    wanted = defaultdict(list)
    for key, (start, end, tid) in ranges.items():
        wanted[tid].append((start, end, key))
    query = (f"SELECT r.start,r.end,r.globalTid,r.correlationId,n.value FROM {RUNTIME} r "
             "JOIN StringIds n ON r.nameId=n.id")
    for start, end, tid, correlation, name in db.execute(query):
        if tid is None or correlation is None:
            continue
        correlation_key = tid >> TID_BITS, correlation
        counts[correlation_key] += 1
        for lo, hi, key in wanted.get(tid, ()):
            if lo <= start <= end <= hi:
                calls[key].append((correlation_key, name))
    graph = {}
    for key in ranges:
        launches = [correlation for correlation, name in calls[key] if name.startswith("cudaGraphLaunch")]
        expected = 1 if native is None else int(native[key][3] is not None)
        if len(launches) != expected:
            if native is None:
                raise ValueError(f"expected one CUDA Graph runtime launch in NVTX range {key}, found {len(launches)}")
            raise ValueError(f"expected {expected} CUDA Graph runtime launches in NVTX range {key}, found {len(launches)}")
        graph[key] = launches[0] if launches else None
        if any(counts[correlation] != 1 for correlation, _ in calls[key]):
            raise ValueError(f"ambiguous CUDA runtime correlation in NVTX range {key}")
    return calls, graph


def _activities(db, calls):
    wanted = {correlation for group in calls.values() for correlation, _ in group}
    activity = defaultdict(list)
    for kind, table in ACTIVITY:
        if kind != "kernel" and not _columns(db, table):
            continue
        columns = _require(db, table, "start", "end", "globalPid", "deviceId", "correlationId")
        if kind == "kernel":
            _require(db, table, "graphNodeId")
        graph_id = "graphNodeId" if "graphNodeId" in columns else "NULL"
        query = f"SELECT start,end,globalPid,deviceId,correlationId,{graph_id} FROM {table}"
        for start, end, pid, device, correlation, node in db.execute(query):
            if pid is None:
                if any(key[1] == correlation for key in wanted):
                    raise ValueError("GPU activity lacks process identity for a selected correlation")
                continue
            key = pid >> TID_BITS, correlation
            if key in wanted:
                if None in (start, end, device) or end <= start:
                    raise ValueError(f"invalid GPU activity for runtime correlation {key}")
                activity[key].append((start, end, device, pid, kind, node))
    return activity


def _times(activity):
    first = min(row[0] for row in activity)
    last = max(row[1] for row in activity)
    kernels = [(lo, hi) for lo, hi, _, _, kind, _ in activity if kind == "kernel"]
    summed = sum(hi - lo for lo, hi in kernels)
    union = _length(_union(kernels))
    return dict(gpu_span_ns=last - first, kernel_sum_ns=summed, kernel_union_ns=union,
                kernel_overlap_excess_ns=summed - union, kernel_count=len(kernels),
                activity_count=len(activity))


def _native_receipts(root, first, last, tp_size, batch):
    from benchmarks.vllm_native_dispatch import SCHEMA

    reference, native = {}, {}
    for rank in range(tp_size):
        receipt = json.loads((Path(root) / f"native-decode-{rank}.json").read_bytes())
        if (receipt["schema"] != SCHEMA or receipt["rank"] != rank
                or len(receipt["steps"]) < last + 1
                or receipt.get("native_nsys_window") != dict(first=first,last=last,
                    first_guard=first-1,last_guard=last+1,scope="verified_nonempty_worker_dispatch")):
            raise ValueError("missing guarded native capture receipt")
        for step in range(first, last + 1):
            row = receipt["steps"][step - 1]
            progress, buckets = row["progress"], row["buckets"]
            if (not 1 <= len(progress) <= batch or len(buckets) > 1
                    or any(type(d) is not int or not 1 <= d <= 512 for d in progress.values())
                    or any(type(bucket) is not int or bucket < len(progress) for bucket in buckets)):
                raise ValueError("invalid native worker receipt in requested window")
            if reference.setdefault(step, row) != row:
                raise ValueError("native worker receipts disagree across ranks")
            native[rank, step] = (len(progress),min(progress.values()),max(progress.values()),
                                  buckets[0] if buckets else None)
    return native


def analyze(path, *, first, last, tp_size, batch, native_receipts=None):
    """Return only GPU work associated with selected rank/ordinal CUDA calls."""
    bounds(f"{first}:{last}")
    if tp_size < 1 or batch < 1:
        raise ValueError("positive TP width and batch are required")
    native = _native_receipts(native_receipts, first, last, tp_size, batch) if native_receipts is not None else None
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        _require(db, "StringIds", "id", "value")
        ranges = _ranges(db, first, last, tp_size, batch, native)
        calls, graph = _runtime_calls(db, ranges, native)
        activity = _activities(db, calls)
    steps, devices = [], {}
    for rank, step in sorted(ranges):
        key = rank, step
        graph_work = activity[graph[key]] if graph[key] is not None else None
        if graph_work is not None and not any(kind == "kernel" and node for _, _, _, _, kind, node in graph_work):
            raise ValueError(f"CUDA Graph launch has no correlated kernel nodes in NVTX range {key}")
        forward = [row for correlation, _ in calls[key] for row in activity[correlation]]
        identities = {(device, pid) for _, _, device, pid, _, _ in forward}
        if len(identities) != 1:
            raise ValueError(f"ambiguous GPU device or process in NVTX range {key}")
        device, pid = identities.pop()
        if devices.setdefault(rank, device) != device:
            raise ValueError(f"GPU device changed for rank {rank}")
        record = dict(rank=rank, ordinal=step, batch=batch, device_id=device, global_pid=pid,
                      graph_correlation_id=graph[key][1] if graph[key] else None,
                      graph=_times(graph_work) if graph_work is not None else None,
                      forward_correlated=_times(forward))
        if native is not None:
            record["batch"], record["min_d"], record["max_d"], record["graph_bucket"] = native[key]
            record["forward_correlation_ids"] = [corr[1] for corr,_ in calls[key] if activity[corr]]
        steps.append(record)
    return dict(first=first, last=last, tp_size=tp_size, batch=batch, steps=steps,
                clock_scope="GPU intervals are per rank; no cross-rank timestamp alignment is assumed.",
                attribution="NVTX selects CUDA runtime calls by worker thread. GPU times use process-scoped "
                            "correlations; only recorded runtime-correlated activity contributes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--range", required=True, dest="span")
    parser.add_argument("--tp-size", required=True, type=int)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--native-receipts", type=Path, help="private native worker receipt directory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        first, last = bounds(args.span)
        result = analyze(args.trace, first=first, last=last, tp_size=args.tp_size, batch=args.batch,
                         native_receipts=args.native_receipts)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
