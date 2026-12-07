"""Aggregate eight-rank timing from a private MiniMax arrival Nsight SQLite."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from benchmarks.minimax_arrival_copy_probe import ASYNC_RESTORE_RANGE
from benchmarks.minimax_arrival_diagnostic_worker import CPU_COPY_RANGE
from benchmarks.nsys_graph_summary import RUNTIME, TID_BITS, _stats
from benchmarks.nsys_pd_ordinals import _activities, _require, _times


CAPTURE = "hisparse_arrival_measure"
PHASES = {f"hisparse_arrival_{name}": name for name in ("commit", "whole_restore", "agree")}
ASYNC_PHASES = {ASYNC_RESTORE_RANGE: "async_commit_restore", CPU_COPY_RANGE: "cpu_copy"}
EVENT_SYNC = re.compile(r"cudaEventSynchronize(?:_v\d+)?")
GRAPH = re.compile(r"cudaGraphLaunch(?:_v\d+)?")
TRIM_NS = 500_000_000


def _ranges(db):
    fields = _require(db, "NVTX_EVENTS", "start", "end", "globalTid")
    if "textId" in fields:
        _require(db, "StringIds", "id", "value")
        join = "LEFT JOIN StringIds n ON v.textId=n.id"
        label = "COALESCE(NULLIF(v.text,''),n.value)" if "text" in fields else "n.value"
    elif "text" in fields:
        join, label = "", "v.text"
    else:
        raise ValueError("Nsight NVTX_EVENTS requires text or textId")
    rows = []
    for row in db.execute(f"SELECT {label},v.start,v.end,v.globalTid FROM NVTX_EVENTS v {join}"):
        if row[0] == CAPTURE or _phase(row[0])[0] is not None:
            rows.append(row)
    return rows


def _phase(label):
    if type(label) is not str:
        return None, None
    if label in PHASES:
        return PHASES[label], None
    prefix, _, suffix = label.partition(":")
    if prefix in ASYNC_PHASES:
        if not re.fullmatch(r"[1-9][0-9]*", suffix):
            raise ValueError("async CPU ticket restore or copy lacks a paired NVTX sequence")
        return ASYNC_PHASES[prefix], int(suffix)
    return None, None


def _interior(start, end, lo, hi):
    return type(start) is int and type(end) is int and lo <= start < end <= hi


def _region(rows, bounds, trim_ns):
    windows = [(start, end) for name, start, end, _ in rows
               if name == CAPTURE and _interior(start, end, 0, float("inf"))]
    if bounds is None:
        if len(windows) != 1:
            raise ValueError("need one closed capture NVTX range or explicit SQLite timeline bounds")
        bounds = windows[0]
    elif windows and windows != [tuple(bounds)]:
        raise ValueError("explicit capture bounds differ from closed capture NVTX range")
    lo, hi = bounds
    if (any(type(value) is not int for value in (lo, hi, trim_ns))
            or lo < 0 or trim_ns < 0 or lo + 2 * trim_ns >= hi):
        raise ValueError("capture is too short for requested trim")
    return lo + trim_ns, hi - trim_ns


def _worker_ranges(rows, process, lo, hi, *, async_copy):
    selected = defaultdict(list)
    dropped = Counter()
    threads, copy_threads = set(), set()
    background = {}
    for label, start, end, tid in rows:
        if type(tid) is not int or tid >> TID_BITS != process:
            continue
        name, ticket = _phase(label)
        if name is None:
            continue
        if name == "cpu_copy":
            if ticket in background:
                raise ValueError("duplicate background CPU copy sequence")
            copy_threads.add(tid)
            background[ticket] = (start, end)
            if not _interior(start, end, lo, hi):
                dropped[name] += 1
            continue
        if _interior(start, end, lo, hi):
            selected[name].append((start, end, ticket))
            threads.add(tid)
        else:
            dropped[name] += 1
    restore = "async_commit_restore" if async_copy else "whole_restore"
    if len(threads) != 1 or any(not selected[name] for name in ("commit", restore, "agree")):
        raise ValueError("rank lacks complete commit/restore/agree or a unique scheduler thread")
    if async_copy and (len(copy_threads) != 1 or threads & copy_threads):
        raise ValueError("rank lacks a distinct single background CPU copy thread")
    for intervals in selected.values():
        intervals.sort()
        if any(prior[1] > current[0] for prior, current in zip(intervals, intervals[1:])):
            raise ValueError("a rank's NVTX phases overlap within one phase type")
    if async_copy:
        valid_copy_intervals = sorted((start, end) for start, end in background.values()
                                      if type(start) is int and type(end) is int and start < end)
        if any(prior[1] > current[0] for prior, current in zip(valid_copy_intervals, valid_copy_intervals[1:])):
            raise ValueError("background CPU copy ranges overlap")
    grouped, paired = [], {}
    seen_tickets = set()
    for start, end, _ in selected["commit"]:
        parts = {}
        for name in (restore, "agree"):
            nested = [(a, b, ticket) for a, b, ticket in selected[name] if start <= a < b <= end]
            if len(nested) != 1:
                raise ValueError("complete commit must contain exactly one restore and agree")
            parts[name] = nested[0][:2]
            if name == restore:
                ticket = nested[0][2]
        if parts[restore][1] > parts["agree"][0]:
            raise ValueError("restore and agree overlap or are reversed")
        if async_copy:
            if ticket in seen_tickets or ticket not in background:
                raise ValueError("async commit lacks a unique paired background CPU copy")
            seen_tickets.add(ticket)
            copy_start, copy_end = background[ticket]
            if not _interior(copy_start, copy_end, lo, hi):
                dropped["commit_background_truncated"] += 1
                continue
            if copy_end > start:
                raise ValueError("async commit began before its CPU copy completed")
            paired[ticket] = (copy_start, copy_end)
        grouped.append(((start, end), parts))
    if async_copy and not paired:
        raise ValueError("rank lacks complete async commit and background CPU copy evidence")
    copies = sorted(paired.values())
    unpaired = sum(ticket not in seen_tickets and _interior(*interval, lo, hi)
                   for ticket, interval in background.items())
    if unpaired:
        dropped["unpaired_cpu_copy"] = unpaired
    return threads.pop(), grouped, dict(dropped), copies


def _calls(db, threads, lo, hi):
    _require(db, RUNTIME, "start", "end", "globalTid", "correlationId", "nameId")
    _require(db, "StringIds", "id", "value")
    counts, sync, launches = Counter(), defaultdict(list), defaultdict(list)
    query = (f"SELECT r.start,r.end,r.globalTid,r.correlationId,n.value FROM {RUNTIME} r "
             "LEFT JOIN StringIds n ON r.nameId=n.id")
    for start, end, tid, correlation, name in db.execute(query):
        if type(tid) is not int:
            continue
        key = (tid >> TID_BITS, correlation)
        counts[key] += 1
        if tid not in threads or not _interior(start, end, lo, hi):
            continue
        if type(name) is not str:
            raise ValueError("selected CUDA runtime call lacks a StringIds name")
        if EVENT_SYNC.fullmatch(name):
            sync[tid].append((start, end))
        if GRAPH.fullmatch(name):
            if type(correlation) is not int:
                raise ValueError("Graph launch lacks a CUDA correlation ID")
            launches[tid].append((start, end, key))
    keys = [key for rank in launches.values() for _, _, key in rank]
    if any(counts[key] != 1 for key in keys):
        raise ValueError("ambiguous process-scoped Graph correlation")
    for rows in launches.values():
        rows.sort()
    activity = _activities(db, {0: [(key, "") for key in keys]})
    return sync, launches, activity


def _stats_by_key(rows):
    return {key: _stats([row[key] for row in rows]) for key in rows[0]} if rows else {}


def analyze(db, rank_to_process, *, capture_bounds=None, trim_ns=TRIM_NS):
    if (set(rank_to_process) != set(range(8)) or len(set(rank_to_process.values())) != 8
            or any(type(pid) is not int or pid <= 0 for pid in rank_to_process.values())):
        raise ValueError("expected authoritative distinct SQLite process keys for TP ranks 0..7")
    rows = _ranges(db)
    phases = {_phase(row[0])[0] for row in rows}
    async_copy = bool(phases.intersection(ASYNC_PHASES.values()))
    if async_copy and "whole_restore" in phases:
        raise ValueError("mixed synchronous and async restore scopes cannot be analyzed together")
    lo, hi = _region(rows, capture_bounds, trim_ns)
    workers = [_worker_ranges(rows, rank_to_process[rank], lo, hi, async_copy=async_copy)
               for rank in range(8)]
    sync, launches, activity = _calls(db, {worker[0] for worker in workers}, lo, hi)
    reports = []
    for rank, (tid, commits, dropped, cpu_copies) in enumerate(workers):
        host, event_sync, phases = [], [], Counter()
        for (start, end), nested in commits:
            host.append({"commit_ns": end - start, **{f"{name}_ns": b - a for name, (a, b) in nested.items()}})
            for a, b in sync[tid]:
                if start <= a < b <= end:
                    phase = next((name for name, (x, y) in nested.items() if x <= a < b <= y), "other_commit")
                    phases[phase] += 1
                    event_sync.append(b - a)
        if not event_sync:
            raise ValueError(f"rank {rank} lacks observed cudaEventSynchronize inside commit")

        graph, included, truncated = [], [], 0
        for start, end, key in launches[tid]:
            gpu = activity[key]
            if not gpu:
                raise ValueError(f"rank {rank} has a Graph launch without correlated GPU activity")
            if not any(kind == "kernel" and node not in (None, 0) for _, _, _, _, kind, node in gpu):
                raise ValueError(f"rank {rank} lacks node-level CUDA Graph kernel evidence")
            if any(not _interior(a, b, lo, hi) for a, b, *_ in gpu):
                included.append(None)
                truncated += 1
                continue
            if len({row[2] for row in gpu}) != 1:
                raise ValueError(f"rank {rank} Graph activity spans multiple devices")
            graph.append(_times(gpu))
            included.append((start, end))
        gaps, covered, copy_overlap = [], [], []
        for left, right in zip(included, included[1:]):
            if left is None or right is None:
                continue
            a, b = left[1], right[0]
            if b < a:
                raise ValueError(f"overlapping host Graph calls on rank {rank}")
            gaps.append(b - a)
            covered.append(sum(max(0, min(end, b) - max(start, a)) for (start, end), _ in commits))
            if async_copy:
                copy_overlap.append(sum(max(0, min(end, b) - max(start, a)) for start, end in cpu_copies))
        if not graph or not gaps:
            raise ValueError(f"rank {rank} lacks consecutive complete CUDA Graph launches")
        reports.append(dict(rank=rank, nvtx_host_wall=_stats_by_key(host), dropped_nvtx=dropped,
                            commit_cuda_event_synchronize_ns=_stats(event_sync), event_sync_calls_by_phase=dict(phases),
                            graph_gpu=_stats_by_key(graph), truncated_graph_launches=truncated,
                            host_graph_submit_gap_ns=_stats(gaps), commit_overlap_with_submit_gap_ns=_stats(covered)))
        if async_copy:
            reports[-1].update(background_cpu_copy_ns=_stats([end - start for start, end in cpu_copies]),
                               background_cpu_copy_overlap_with_submit_gap_ns=_stats(copy_overlap))
    scopes = dict(nvtx="host wall time; nested phases overlap parent commit",
                  event_sync="CUDA API host wall time; no claim of pure import wait",
                  graph="process-scoped CUDA runtime correlation; per-Graph GPU span and sum/union",
                  gap="same scheduler thread consecutive Graph API end-to-next-start; not GPU idle",
                  commit_gap_overlap="duration intersection; not causal attribution")
    if async_copy:
        scopes.update(nvtx="scheduler host wall time for complete ticket pairs; "
                           "async restore excludes the prior worker copy",
                      background_cpu_copy="separate worker thread; paired full NVTX ranges only; "
                                          "may overlap scheduler work, do not add host durations",
                      background_cpu_copy_gap_overlap="duration intersection; not causal attribution")
    return dict(schema=("minimax-arrival-nsys-async-summary-v1" if async_copy
                        else "minimax-arrival-nsys-summary-v1"), analyzed_window_ns=hi-lo,
                trim_each_edge_ns=trim_ns, ranks=reports,
                scopes=scopes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--rank-map", type=Path, required=True,
                        help="private JSON mapping rank string to the serialized process key (globalTid >> 24)")
    parser.add_argument("--capture-bounds", type=int, nargs=2, metavar=("START_NS", "END_NS"))
    args = parser.parse_args()
    mapping = {int(k): v for k, v in json.loads(args.rank_map.read_bytes()).items()}
    with closing(sqlite3.connect(args.sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        print(json.dumps(analyze(db, mapping, capture_bounds=args.capture_bounds), indent=2))


if __name__ == "__main__":
    main()
