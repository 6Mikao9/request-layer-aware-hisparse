"""Measure verified MiniMax sparse attention kernels in an exact Nsight window."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from statistics import median

from benchmarks.nsys_layer_timeline import PROFILES, _length, _union, parse_layers
from benchmarks.nsys_pd_ordinals import _require, analyze as exact_ordinals
from benchmarks.pd_nsight_window import bounds


KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"
SYMBOL_KIND = {symbol: kind for kind, symbols in PROFILES["minimax_m3"].items() for symbol in symbols}
SYMBOL_PATTERN = re.compile(r"(?<![\w$])(" + "|".join(map(re.escape, SYMBOL_KIND)) + r")(?![\w$])")


def _sparse_kind(full_names, short_name):
    for name in full_names:
        if not name:
            continue
        # Full fields may contain a qualified C++ signature or a plain Triton symbol.
        match = SYMBOL_PATTERN.search(name)
        if match:
            return SYMBOL_KIND[match.group(1)]
    # A short label can be used only when it exactly equals a pinned source symbol.
    return SYMBOL_KIND.get(short_name)


def _sparse_stages(kernels, layers, offloaded, context):
    streams = {kernel[3] for kernel in kernels}
    if kernels and (len(streams) != 1 or None in streams):
        raise ValueError(f"missing or mixed sparse kernel streams in {context}")
    staged = []
    pending = []
    for start, end, kind, stream in kernels:
        pending.append((start, end, kind, stream))
        if kind != "merge":
            continue
        if len(staged) >= len(layers):
            raise ValueError(f"extra sparse merge kernel in {context}")
        layer = layers[len(staged)]
        expected = ["swap", "attention", "merge"] if layer in offloaded else ["attention", "merge"]
        if [name for _, _, name, _ in pending] != expected:
            raise ValueError(f"unexpected sparse kernel sequence for layer {layer} in {context}")
        if any(left[0] >= right[0] or left[1] >= right[1] for left, right in zip(pending, pending[1:])):
            raise ValueError(f"unordered sparse kernel timestamps for layer {layer} in {context}")
        main, merge = pending[-2:]
        intervals = [(lo, hi) for lo, hi, _, _ in pending]
        overlap = sum(hi - lo for lo, hi in intervals) - _length(_union(intervals))
        staged.append(dict(layer=layer,
                           stream_id=stream, reported_overlap_ns=overlap,
                           swap_route_kernel_ns=pending[0][1] - pending[0][0] if layer in offloaded else None,
                           main_attention_kernel_ns=main[1] - main[0], merge_kernel_ns=merge[1] - merge[0],
                           main_to_merge_gpu_span_ns=merge[1] - main[0],
                           swap_to_merge_gpu_span_ns=merge[1] - pending[0][0] if layer in offloaded else None))
        pending = []
    if pending or len(staged) != len(layers):
        raise ValueError(f"incomplete sparse kernel stages in {context}")
    return staged


def analyze(trace, *, first, last, tp_size, batch, layers, offloaded):
    """Bind one source-ordered main/merge pair per layer to exact replay ordinals.

    The layer and offload orders come from the pinned model/config. Other
    kernels are deliberately not assigned to decoder layers by timestamp.
    """
    if not layers or list(layers) != sorted(set(layers)) or not set(offloaded) <= set(layers):
        raise ValueError("need ascending sparse model layers and their actual offloaded subset")
    result = exact_ordinals(trace, first=first, last=last, tp_size=tp_size, batch=batch)
    steps = {(step["global_pid"], step["device_id"], step["graph_correlation_id"]): step
             for step in result["steps"]}
    groups = defaultdict(list)
    with closing(sqlite3.connect(Path(trace).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        columns = _require(db, KERNEL, "start", "end", "globalPid", "deviceId", "correlationId",
                           "shortName", "graphNodeId", "streamId")
        names = dict(db.execute("SELECT id, value FROM StringIds"))
        demangled = "demangledName" if "demangledName" in columns else "NULL"
        mangled = "mangledName" if "mangledName" in columns else "NULL"
        rows = db.execute(f"SELECT globalPid,deviceId,correlationId,start,end,shortName,{demangled},{mangled},streamId FROM {KERNEL} "
                          "WHERE graphNodeId IS NOT NULL AND graphNodeId != 0")
        kinds = {}
        for pid, device, correlation, start, end, short, demangled_id, mangled_id, stream in rows:
            key = pid, device, correlation
            if key not in steps:
                continue
            identifiers = short, demangled_id, mangled_id
            if identifiers not in kinds:
                kinds[identifiers] = _sparse_kind((names.get(demangled_id), names.get(mangled_id)), names.get(short))
            if kind := kinds[identifiers]:
                groups[key].append((start, end, kind, stream))
    for key, step in steps.items():
        kernels = sorted(groups[key], key=lambda row: row[0])
        step["sparse_stages"] = _sparse_stages(kernels, layers, offloaded,
                                               f"rank {step['rank']} ordinal {step['ordinal']}")
        step["recognized_sparse_kernel_union_ns"] = _length(_union([(lo, hi) for lo, hi, _, _ in kernels]))

    fields = ("swap_route_kernel_ns", "main_attention_kernel_ns", "merge_kernel_ns",
              "main_to_merge_gpu_span_ns", "swap_to_merge_gpu_span_ns", "reported_overlap_ns")
    summary = []
    for rank in range(tp_size):
        rank_steps = [row["sparse_stages"] for row in result["steps"] if row["rank"] == rank]
        for layer, rows in zip(layers, zip(*rank_steps), strict=True):
            values = {field: [row[field] for row in rows] for field in fields}
            summary.append(dict(rank=rank, layer=layer,
                                **{field: median(samples) if None not in samples else None
                                   for field, samples in values.items()}))

    result["rank_layer_medians"] = summary
    result["measurement_scope"] = (
        "Main sparse attention and merge kernels, plus the pinned swap/route kernel on declared offloaded "
        "layers. Spans include gaps between these kernels. Projection, index/top-k, FFN, and whole decoder "
        "layer timings are unavailable from these markers. Swap/route kernel time includes its internal work. "
        "Spans use recorded endpoints. Reported overlap counts duplicate time in the exported timestamps "
        "and does not establish concurrent execution or a critical path."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--range", required=True, dest="span")
    parser.add_argument("--tp-size", required=True, type=int)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--layers", required=True)
    parser.add_argument("--offloaded", required=True, help="declared offloaded layer IDs, or none")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        first, last = bounds(args.span)
        result = analyze(args.trace, first=first, last=last, tp_size=args.tp_size, batch=args.batch,
                         layers=parse_layers(args.layers),
                         offloaded=set() if args.offloaded == "none" else set(parse_layers(args.offloaded)))
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
