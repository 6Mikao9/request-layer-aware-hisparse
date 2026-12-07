"""Profile-only CUDA Graph markers for true MiniMax module boundaries."""

import argparse
from contextlib import closing
import ctypes
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3

from benchmarks.nsys_minimax_attention import _sparse_kind
from benchmarks.nsys_pd_ordinals import _require, analyze as exact_ordinals
from benchmarks.nsys_layer_timeline import parse_layers
from benchmarks.pd_nsight_window import CaptureWindow, bounds


MODEL_SOURCE_SHA256 = "a60deed8241d8dcf45148af331d61ccdcbf3c1aa1676a2cd4ce9b9d8b9d342fd"
MARKERS = (
    "mm_marker_decoder_begin", "mm_marker_attention_begin",
    "mm_marker_attention_end", "mm_marker_decoder_end",
)
KERNEL = "CUPTI_ACTIVITY_KIND_KERNEL"


def _launcher(library, expected_sha256, torch):
    if sha256(Path(library).read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("MiniMax marker binary SHA-256 differs")
    # Retain the DSO for as long as a captured graph can reference its functions.
    binary = ctypes.CDLL(str(Path(library).resolve()))
    call = binary.mm_launch_layer_marker
    call.argtypes = (ctypes.c_int, ctypes.c_void_p)
    call.restype = ctypes.c_int

    def launch(stage):
        status = call(stage, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"MiniMax CUDA marker launch failed ({status})")

    return launch


def _wrap(original, launch, torch, first_stage, last_stage, on_capture=None, decode_only=False):
    @wraps(original)
    def forward(self, *args, **kwargs):
        nonlocal on_capture
        active = torch.cuda.is_current_stream_capturing()
        if active and decode_only:
            batch = kwargs["forward_batch"] if "forward_batch" in kwargs else args[2]
            active = batch.forward_mode.is_decode()
        if not active:
            return original(self, *args, **kwargs)
        if on_capture is not None:
            on_capture()
            on_capture = None
        launch(first_stage)
        result = original(self, *args, **kwargs)
        launch(last_stage)
        return result

    return forward


def install(module, *, library, binary_sha256, source_sha256=MODEL_SOURCE_SHA256, on_capture=None):
    """Wrap the pinned model before Graph capture, only in the profiled worker."""
    if not os.environ.get("HISPARSE_PD_NSYS_RANGE"):
        raise ValueError("MiniMax layer markers require a profiled ordinal window")
    if module.__name__ != "sglang.srt.models.minimax_m3":
        raise ValueError("unexpected MiniMax marker target module")
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != source_sha256:
        raise ValueError("MiniMax marker model source SHA-256 differs")
    if getattr(module, "_mm_layer_markers_installed", False):
        raise ValueError("MiniMax layer markers have already been installed")
    decoder, attention = module.MiniMaxM3DecoderLayer, module.MiniMaxM3Attention
    if decoder.attention_cls is not attention:
        raise ValueError("MiniMax decoder uses a different attention module")
    import torch

    launch = _launcher(library, binary_sha256, torch)
    decoder.forward = _wrap(decoder.forward, launch, torch, 0, 3, on_capture, decode_only=True)
    attention.forward = _wrap(attention.forward, launch, torch, 1, 2, decode_only=True)
    module._mm_layer_markers_installed = True


def _durations(kernels, layers, offloaded):
    # Rows are (begin_ns, end_ns, stream, node_id, marker_or_swap).
    markers = [row for row in kernels if row[4] in MARKERS]
    if [k[4] for k in markers] != list(MARKERS) * len(layers):
        raise ValueError("incomplete or unordered decoder and attention marker nodes")
    if (len({k[2] for k in markers}) != 1 or markers[0][2] is None
            or not all(k[3] for k in markers) or len({k[3] for k in markers}) != len(markers)
            or any(a[1] > b[0] for a, b in zip(markers, markers[1:]))):
        raise ValueError("marker stream, node identity or nesting check failed")
    swaps = [row for row in kernels if row[4] == "swap"]
    results = []
    matched = 0
    for index, layer in enumerate(layers):
        begin, attn_begin, attn_end, end = markers[index * 4:index * 4 + 4]
        swap = [row for row in swaps if attn_begin[1] <= row[0] <= row[1] <= attn_end[0]]
        if len(swap) != int(layer in offloaded) or any(row[2] != begin[2] for row in swap):
            raise ValueError(f"swap count or stream differs from layer {layer} marker contract")
        matched += len(swap)
        results.append(dict(layer=layer, decoder_ns=end[0] - begin[1],
                            attention_ns=attn_end[0] - attn_begin[1],
                            swap_ns=swap[0][1] - swap[0][0] if swap else 0))
    if matched != len(swaps):
        raise ValueError("unattributed swap kernel in selected Graph")
    return results, tuple(k[3] for k in markers)


def analyze(path, *, first, last, tp_size, batch, layers, offloaded):
    layers = tuple(layers)
    if not layers or sorted(set(layers)) != list(layers) or not set(offloaded) <= set(layers):
        raise ValueError("invalid layer or offload contract")
    window = exact_ordinals(path, first=first, last=last, tp_size=tp_size, batch=batch)
    node_templates = {}
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        columns = _require(db, KERNEL, "start", "end", "streamId", "graphNodeId",
                           "globalPid", "deviceId", "correlationId", "shortName")
        names = [column for column in ("demangledName", "mangledName") if column in columns]
        outputs = ["k.start", "k.end", "k.streamId", "k.graphNodeId", "short.value"]
        joins = ["LEFT JOIN StringIds short ON k.shortName=short.id"]
        for index, name in enumerate(names):
            outputs.append(f"n{index}.value")
            joins.append(f"LEFT JOIN StringIds n{index} ON k.{name}=n{index}.id")
        query = (f"SELECT {','.join(outputs)} FROM {KERNEL} k {' '.join(joins)} "
                 "WHERE k.globalPid=? AND k.deviceId=? AND k.correlationId=? "
                 "AND k.graphNodeId>0 ORDER BY k.start,k.end")
        for step in window["steps"]:
            callbacks = []
            for start, end, stream, node, short, *full_names in db.execute(
                query, (step["global_pid"], step["device_id"], step["graph_correlation_id"])
            ):
                marker = next((name for name in (short, *full_names) if name in MARKERS), None)
                kind = marker or _sparse_kind(full_names, short)
                callbacks.append((start, end, stream, node, kind))
            result, node_ids = _durations(callbacks, layers, offloaded)
            if node_templates.setdefault(step["rank"], node_ids) != node_ids:
                raise ValueError("captured marker node template changed in the selected window")
            step["module_boundaries"] = result
    window["marker_scope"] = (
        "Primary-stream GPU intervals from entry marker end to exit marker start. "
        "Module intervals include scheduled gaps and joined work. Instrumented timing only."
    )
    return window


def gate(library, binary_sha256):
    import torch

    if not os.environ.get("HISPARSE_PD_NSYS_RANGE"):
        raise ValueError("launch the gate via benchmarks.pd_nsight_window")
    launch = _launcher(library, binary_sha256, torch)
    data = torch.ones(64, device="cuda")

    def attention(_, x):
        x.add_(2)

    marked_attention = _wrap(attention, launch, torch, 1, 2)

    def decoder(_, x):
        x.add_(1)
        marked_attention(None, x)
        x.add_(4)

    marked_decoder = _wrap(decoder, launch, torch, 0, 3)

    def body():
        for _ in range(2):
            marked_decoder(None, data)

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        body()
    torch.cuda.current_stream().wait_stream(warm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    data.fill_(1)
    capture = CaptureWindow.from_env(0)
    for ordinal in range(1, capture.last + 2):
        with capture.step(ordinal, 1):
            graph.replay()
    if not bool((data == 1 + 14 * (capture.last + 1)).all()):
        raise RuntimeError("marker gate changed the Graph payload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    small = commands.add_parser("gate")
    small.add_argument("library", type=Path)
    small.add_argument("binary_sha256")
    trace = commands.add_parser("analyze")
    trace.add_argument("trace", type=Path)
    trace.add_argument("--range", required=True, dest="span")
    trace.add_argument("--tp-size", required=True, type=int)
    trace.add_argument("--batch", required=True, type=int)
    trace.add_argument("--layers", required=True)
    trace.add_argument("--offloaded", default="none")
    trace.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "gate":
        gate(args.library, args.binary_sha256)
        return
    first, last = bounds(args.span)
    result = analyze(args.trace, first=first, last=last, tp_size=args.tp_size, batch=args.batch,
                     layers=parse_layers(args.layers),
                     offloaded=set() if args.offloaded == "none" else set(parse_layers(args.offloaded)))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)


if __name__ == "__main__":
    main()
