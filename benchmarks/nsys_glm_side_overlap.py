"""Measure how much follower gather and resolve time runs beside compute in a GLM shortwave Nsight export."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

from benchmarks.nsys_engine_components import category
from benchmarks.nsys_graph_summary import RUNTIME, TID_BITS
from benchmarks.nsys_layer_timeline import _length, _union
from benchmarks.nsys_pd_ordinals import _ranges, _require


LABEL = re.compile(r"glm-side/rank=(\d+)/D=(\d+)/B=(\d+)")
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"


def intersection_ns(left, right):
    """Length of the intersection of two sets of GPU time intervals."""
    left, right = iter(_union(left)), iter(_union(right))
    a, b = next(left, None), next(right, None)
    overlap = 0
    while a is not None and b is not None:
        overlap += max(0, min(a[1], b[1]) - max(a[0], b[0]))
        if a[1] < b[1]:
            a = next(left, None)
        else:
            b = next(right, None)
    return overlap


def _calls(db, ranges):
    _require(db, RUNTIME, "start", "end", "globalTid", "correlationId", "nameId")
    by_thread = defaultdict(list)
    for step, (start, end, tid) in ranges.items():
        by_thread[tid].append((start, end, step))
    calls = {}
    for lo, hi, tid, corr, name in db.execute(
        f"SELECT r.start,r.end,r.globalTid,r.correlationId,s.value FROM {RUNTIME} r "
        "JOIN StringIds s ON r.nameId=s.id"
    ):
        if corr is None:
            continue
        for start, end, step in by_thread.get(tid, ()):
            if start <= lo <= hi <= end:
                key = tid >> TID_BITS, corr
                if key in calls:
                    raise ValueError(f"ambiguous worker CUDA call {key}")
                calls[key] = step, name
    return calls


def analyze(path, receipt, expected_gathers, expected_resolves=None):
    first, last = receipt["first"], receipt["last"]
    ranks = receipt["ranks"]
    if sorted(row["rank"] for row in ranks) != list(range(4)) or any(
        row["steps"] != last - first + 1 or row["buckets"] != [4] * (last - first + 1)
        for row in ranks
    ):
        raise ValueError("GLM profile has no complete B4 Graph receipt")
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        ranges = _ranges(db, first, last, 4, 4, label_pattern=LABEL)
        calls = _calls(db, ranges)
        _require(db, KERNEL, "start", "end", "globalPid", "deviceId", "contextId",
                 "streamId", "correlationId", "graphNodeId", "demangledName")
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        kernels = defaultdict(list)
        rank_pid = {tid >> TID_BITS for _, _, tid in ranges.values()}
        unmatched = 0
        for lo, hi, pid, device, context, stream, corr, node, name_id in db.execute(
            f"SELECT start,end,globalPid,deviceId,contextId,streamId,correlationId,graphNodeId,demangledName FROM {KERNEL}"
        ):
            if pid is None or (process := pid >> TID_BITS) not in rank_pid:
                continue
            name = names[name_id]
            gather = "hisparse_gather_compact_kernel" in name
            resolve = "hisparse_resolve_residency_kernel" in name
            owner = calls.get((process, corr))
            if owner is None:
                unmatched += gather or resolve
                continue
            if not 0 <= lo < hi:
                raise ValueError("invalid GLM GPU kernel interval")
            step, api = owner
            if api.startswith("cudaGraphLaunch") and not node:
                raise ValueError(f"Graph kernel lacks node ID at {step}")
            collective = category(name, native=True) == "tp_collective_named_kernels"
            kernels[step].append((lo, hi, device, context, stream, bool(node), gather, collective, resolve))
    if unmatched:
        raise ValueError(f"unattributed gather or resolve kernels: {unmatched}")
    steps = []
    for key in sorted(ranges):
        rows = kernels[key]
        gather = [row for row in rows if row[6]]
        resolve = [row[:2] for row in rows if row[8]]
        compute = [row for row in rows if not row[6] and not row[7] and not row[8]]
        collective = [row for row in rows if row[7]]
        if (len(gather) != expected_gathers or expected_resolves not in (None, len(resolve))
                or not compute or not any(row[5] for row in rows) or len({row[2:4] for row in rows}) != 1):
            raise ValueError(f"unexpected GLM GPU work for rank/step {key}")
        intervals = [row[:2] for row in gather]
        gather_ns = _length(_union(intervals))
        beside = [row[:2] for row in compute + collective]
        overlap_ns = intersection_ns(intervals, beside)
        # A resolve on the compute stream has nothing beside it. One on the side stream is covered like a gather.
        resolve_ns = _length(_union(resolve))
        steps.append(dict(rank=key[0], ordinal=key[1], device_id=rows[0][2],
                          gpu_span_ns=max(row[1] for row in rows)-min(row[0] for row in rows),
                          gather_ns=gather_ns, overlap_ns=overlap_ns, uncovered_ns=gather_ns-overlap_ns,
                          resolves=len(resolve), resolve_ns=resolve_ns,
                          resolve_uncovered_ns=resolve_ns-intersection_ns(resolve, beside),
                          compute_overlap_ns=intersection_ns(intervals, [row[:2] for row in compute]),
                          collective_overlap_ns=intersection_ns(intervals, [row[:2] for row in collective]),
                          gather_streams=sorted({row[4] for row in gather}),
                          graph_streams=sorted({row[4] for row in compute if row[5]}),
                          captured_gathers=sum(row[5] for row in gather)))
    rank_devices = {rank: {row["device_id"] for row in steps if row["rank"] == rank} for rank in range(4)}
    if any(len(devices) != 1 for devices in rank_devices.values()) or len(set.union(*rank_devices.values())) != 4:
        raise ValueError("GLM profile requires four stable rank-to-device mappings")
    by_ordinal = [[row for row in steps if row["ordinal"] == ordinal] for ordinal in range(first, last + 1)]
    critical = [max(rows, key=lambda row: row["gpu_span_ns"]) for rows in by_ordinal]
    return dict(first=first, last=last, rank_steps=len(steps), gathers_per_rank_step=expected_gathers,
                overlap_fraction=sum(row["overlap_ns"] for row in steps) / sum(row["gather_ns"] for row in steps),
                longest_rank_p50_us={key.removesuffix("_ns"): median(row[key] for row in critical) / 1e3
                                     for key in ("gpu_span_ns", "gather_ns", "overlap_ns", "uncovered_ns",
                                                 "resolve_ns", "resolve_uncovered_ns")},
                steps=steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gathers", type=int, required=True)
    parser.add_argument("--resolves", type=int, help="also require this many resolve kernels per rank and step")
    args = parser.parse_args()
    if args.gathers <= 0 or (args.resolves is not None and args.resolves <= 0):
        parser.error("positive gather and resolve counts required")
    result = analyze(args.sqlite, json.loads(args.receipt.read_bytes())["profile"], args.gathers, args.resolves)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
