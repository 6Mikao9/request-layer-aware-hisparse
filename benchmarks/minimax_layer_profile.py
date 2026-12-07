"""Run the MiniMax steady decoder with diagnostic-only CUDA layer markers."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

from benchmarks import minimax_layer_markers as markers
from benchmarks import minimax_layer_profile_worker as worker


def startup_receipts(root, cfg):
    expected = {f"startup-rank-{rank}.json" for rank in range(cfg["tp"])}
    if {path.name for path in root.glob("startup-rank-*.json")} != expected:
        raise ValueError("incomplete MiniMax layer marker capture receipts")
    receipts = []
    for rank in range(cfg["tp"]):
        row = json.loads((root / f"startup-rank-{rank}.json").read_bytes())
        if (row.get("schema") != "minimax-layer-marker-startup-v1"
                or row.get("model_module") != worker.MODEL
                or row.get("stage") != "decoder_graph_capture"
                or type(row.get("pid")) is not int or row["pid"] <= 0
                or type(row.get("rank")) is not int or row["rank"] != rank
                or any(row.get(name) != cfg[name]
                       for name in ("tp", "range", "source_sha256", "binary_sha256"))):
            raise ValueError("MiniMax layer marker capture receipt differs from launch")
        receipts.append(row)
    if len({row["pid"] for row in receipts}) != cfg["tp"]:
        raise ValueError("MiniMax layer markers require a distinct worker PID per TP rank")
    return receipts


def instrument(steady, *, library, binary_sha256, source_sha256, span):
    original = steady.run

    def run(a, runner):
        tp = steady.tensor_parallel_size(a)
        if a.arm not in ("A", "B", "D", "E") or not a.execute or tp not in (4, 8):
            raise ValueError("layer profiling requires an executed MiniMax TP4 or TP8 steady decoder")
        service, save = runner.base.service, runner.base.save
        root = a.out.resolve() / "layer-profile"
        cfg = dict(tp=tp, out=str(root), range=span, library=str(library),
                   source_sha256=source_sha256, binary_sha256=binary_sha256)

        def profile_service(cmd, env, destination, port):
            if worker.ENV in env:
                raise ValueError("worker already has a MiniMax layer profile")
            worker.validate_environment(env, span)
            root.mkdir(mode=0o700)
            config_path = root / "config.json"
            save(config_path, cfg)
            probe = Path(__file__).resolve().parent / "minimax_layer_profile_probe"
            env = dict(env, **{worker.ENV: str(config_path)},
                       PYTHONPATH=os.pathsep.join((str(probe), env["PYTHONPATH"])))
            return service(cmd, env, destination, port)

        def profile_save(path, obj):
            if path.parent == a.out.resolve() and path.name in {
                "complete.json", "performance-complete.json", "diagnostic-summary.json",
            }:
                obj = dict(obj, timing_qualified=False, diagnostic_kind="cuda-layer-boundaries")
                if path.name != "diagnostic-summary.json":
                    receipts = startup_receipts(root, cfg)
                    obj.update(marker_startup_receipts=receipts)
                    path = root / "profile-complete.json"
            return save(path, obj)

        runner.base.service, runner.base.save = profile_service, profile_save
        try:
            return original(a, runner)
        finally:
            runner.base.service, runner.base.save = service, save

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marker-library", type=Path, required=True)
    parser.add_argument("--marker-binary-sha256", required=True)
    parser.add_argument("--marker-source-sha256", default=markers.MODEL_SOURCE_SHA256)
    parser.add_argument("steady_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    span = worker.validate_environment(os.environ)
    if worker.ENV in os.environ:
        parser.error("recursive layer profile invocation")
    if not re.fullmatch(r"[0-9a-f]{64}", args.marker_source_sha256):
        parser.error("expected a lowercase model source SHA-256")
    library = args.marker_library.resolve()
    if worker.binary_digest(library) != args.marker_binary_sha256:
        parser.error("marker binary SHA-256 differs")
    if not args.steady_args or args.steady_args[0] != "--":
        parser.error("pass steady decoder CLI arguments after --")

    from benchmarks import minimax_pd_steady as steady

    saved_run, saved_argv = steady.run, sys.argv
    steady.run = instrument(steady, library=library, binary_sha256=args.marker_binary_sha256,
                            source_sha256=args.marker_source_sha256, span=span)
    sys.argv = [saved_argv[0], *args.steady_args[1:]]
    try:
        steady.main()
    finally:
        steady.run, sys.argv = saved_run, saved_argv


if __name__ == "__main__":
    main()
