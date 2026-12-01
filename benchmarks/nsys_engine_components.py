"""Describe matched Graph kernel work; this is not a causal or module wall-time breakdown."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median

from benchmarks.nsys_pd_ordinals import analyze


def category(name, *, native=False):
    lowered = name.lower()
    if "marlin_moe" in lowered:
        return "moe_expert_gemm"
    if "load_cache_to_device_buffer_kernel" in name or (
        any(token in lowered for token in ("hisparse_resolve_residency_kernel", "hisparse_gather_plan_kernel",
                                           "hisparse_gather_compact_kernel")) if native else "hisparse_" in lowered
    ):
        return "kv_resolve_gather"
    if native and any(token in lowered for token in ("hisparse_invalidate_written_slots_kernel",
                                                      "fused_minimax_m3_qknorm_rope_kv_insert")):
        return "kv_write_or_invalidate"
    if "_gqa" in name and "sparse_decode" in name:
        return "sparse_attention_main"
    if "merge" in lowered and "attn" in lowered:
        return "attention_merge"
    if any(token in name for token in ("_decode_score_kernel", "_decode_index_score_kernel",
                                       "_topk_index", "_index_topk")):
        return "index_score_topk"
    if any(token in lowered for token in ("all_reduce", "allreduce", "cross_device_reduce", "nccl")):
        return "tp_collective_named_kernels"
    if any(token in lowered for token in ("marlin::marlin", "gemm", "splitkreduce")):
        return "other_gemm_and_reduction"
    return "other_kernels"


def _native_components(path, exact):
    by_key = {}
    for row in exact["steps"]:
        for correlation in row["forward_correlation_ids"]:
            key = (row["global_pid"], correlation)
            if key in by_key:
                raise ValueError("native forward correlations overlap dispatches")
            by_key[key] = row
    work = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        query = ("SELECT globalPid,correlationId,demangledName,start,end,graphNodeId,gridX,gridY,gridZ "
                 "FROM CUPTI_ACTIVITY_KIND_KERNEL")
        for pid, correlation, name_id, start, end, node, gx, gy, gz in db.execute(query):
            if (row := by_key.get((pid, correlation))) is None:
                continue
            name = names.get(name_id)
            if not name or "..." in name or any(type(x) is not int or x <= 0 for x in (gx, gy, gz)):
                raise ValueError("native kernel lacks a full demangled name or valid grid")
            in_graph = correlation == row["graph_correlation_id"]
            if in_graph and not node:
                raise ValueError("native Graph kernel lacks a node identity")
            key = category(name, native=True), name, (gx, gy, gz), in_graph
            counters = work[row["rank"], row["ordinal"]][key]
            counters[0] += 1
            counters[1] += end - start
    for row in exact["steps"]:
        kernels = work[row["rank"], row["ordinal"]]
        if sum(count for count, _ in kernels.values()) != row["forward_correlated"]["kernel_count"]:
            raise ValueError("native kernel catalog disagrees with correlated forward activity")
        del row["forward_correlation_ids"]
        row["kernels"] = [dict(category=kind,name=name,grid=grid,in_graph=inside,
                               count=count,sum_duration_ns=duration)
                          for (kind,name,grid,inside),(count,duration) in sorted(kernels.items())]
    exact["window_scope"] = "verified_nonempty_worker_dispatch"
    return exact


def summarize(path, *, first, last, tp_size, batch, native_receipts=None):
    exact = analyze(path, first=first, last=last, tp_size=tp_size, batch=batch,
                    native_receipts=native_receipts)
    if native_receipts is not None:
        return _native_components(path, exact)
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        names = dict(db.execute("SELECT id,value FROM StringIds"))
        activity = defaultdict(list)
        for pid, correlation, name, start, end, node in db.execute(
            "SELECT globalPid,correlationId,demangledName,start,end,graphNodeId "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            activity[pid, correlation].append((names[name], start, end, node))
    finally:
        db.close()
    rows, by_step = [], defaultdict(list)
    for record in exact["steps"]:
        nodes = activity[record["global_pid"], record["graph_correlation_id"]]
        if len(nodes) != record["graph"]["kernel_count"] or any(not node[3] for node in nodes):
            raise ValueError("Graph kernel count or node identity disagrees with exact-ordinal analysis")
        work, counts = Counter(), Counter()
        for name, start, end, _ in nodes:
            kind = category(name)
            work[kind] += (end - start) / 1e6
            counts[kind] += 1
        row = dict(rank=record["rank"], step=record["ordinal"],
                   graph_span_ms=record["graph"]["gpu_span_ns"] / 1e6,
                   kernel_sum_ms=record["graph"]["kernel_sum_ns"] / 1e6,
                   kernel_union_ms=record["graph"]["kernel_union_ns"] / 1e6,
                   kernel_work_ms=dict(work), kernel_counts=dict(counts))
        rows.append(row)
        by_step[row["step"]].append(row)
    critical = [max(group, key=lambda row: row["graph_span_ms"]) for group in by_step.values()]
    kinds = sorted({kind for row in rows for kind in row["kernel_work_ms"]})
    attention_counts = sorted({row["kernel_counts"].get("sparse_attention_main", 0) for row in rows})
    expert_counts = sorted({row["kernel_counts"].get("moe_expert_gemm", 0) for row in rows})
    if attention_counts != [60] or expert_counts != [114]:
        raise ValueError(f"unexpected MiniMax Graph coverage: attention={attention_counts}, expert={expert_counts}")
    return dict(first=first, last=last, tp=tp_size, batch=batch, rank_steps=len(rows),
                semantics="For each ordinal choose the rank with the longest complete Graph span. "
                          "Report medians of that rank's named-kernel sums; sums include overlaps and "
                          "are not causal contributions or full attention/decoder module times.",
                graph_span_p50_ms=median(row["graph_span_ms"] for row in critical),
                critical_rank_counts=dict(Counter(row["rank"] for row in critical)),
                critical_kernel_work_p50_ms={kind: median(row["kernel_work_ms"].get(kind, 0)
                                                        for row in critical) for kind in kinds},
                graph_attention_kernel_counts=attention_counts,
                graph_expert_gemm_counts=expert_counts,
                per_rank_step=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="append", required=True, help="ARM=SQLite path")
    parser.add_argument("--first", type=int, default=34)
    parser.add_argument("--last", type=int, default=64)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--native-receipts", type=Path, help="private native worker receipts for one trace")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.native_receipts is not None and len(args.trace) != 1:
        parser.error("native worker receipts must correspond to exactly one trace")
    result = {"analyzer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "arms": {}}
    for spec in args.trace:
        arm, path = spec.split("=", 1)
        if arm in result["arms"]:
            raise ValueError("duplicate arm")
        result["arms"][arm] = summarize(path, first=args.first, last=args.last, tp_size=args.tp, batch=args.batch,
                                        native_receipts=args.native_receipts)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
