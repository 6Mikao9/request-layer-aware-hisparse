"""Sequential MiniMax M3.1 TP4 SSD capture and TP8 eager correctness replay."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def committed(root, rids=None):
    rows = [json.loads(line) for line in (root / "completed.jsonl").read_bytes().splitlines()]
    if len({row["rid"] for row in rows}) != len(rows):
        raise ValueError("duplicate producer ledger ID")
    if rids:
        by_id = {row["rid"]: row for row in rows}
        if len(set(rids)) != 3 or any(rid not in by_id for rid in rids):
            raise ValueError("select three distinct committed request IDs")
        rows = [by_id[rid] for rid in rids]
    if len(rows) != 3:
        raise ValueError("the B1 receiver requires three distinct committed requests")
    manifests = []
    for row in rows:
        if not re.fullmatch(r"tp4-[a-f0-9]{24}", row["rid"]):
            raise ValueError("invalid producer request ID")
        path = root / "requests" / row["rid"] / "manifest.json"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["manifest_sha256"]:
            raise ValueError("committed manifest digest mismatch")
        manifests.append(path)
    return manifests


REPO = Path(__file__).resolve().parents[1]
RUNNER_SHA = "907d66e500ac5d773867c05913e896c566661feef08e149c5fd33cb89e86a165"


def bind_elastic(runner, args):
    stock_command = runner.command
    stock_environment = runner.environment

    def command(options, arm):
        original = stock_command(options, arm)
        if getattr(args, "decode_graph", False):
            original.remove("--disable-cuda-graph")
            original.remove("--disable-prefill-cuda-graph")
            original.extend(["--cuda-graph-config", '{"decode":{"backend":"full","bs":[1]},"prefill":{"backend":"disabled"}}'])
        if arm == "baseline":
            return original
        upstream = original[original.index("--model-path"):]
        return [sys.executable, "-u", "-m", "runtime.launch", "--hisparse-elastic-config",
                str(args.elastic_config.resolve(strict=True)), "--sm80-bf16-projections", "--", *upstream]

    def environment(options, graph, pythonroot, manifest, receipts):
        env = stock_environment(options, graph, pythonroot, manifest, receipts)
        env["CUDA_VISIBLE_DEVICES"] = args.devices
        if manifest:
            env["HISPARSE_MINIMAX_FILE_HANDOFF"] = "1"
            env["PYTHONPATH"] = str(REPO) + os.pathsep + env["PYTHONPATH"]
        return env

    runner.command = command
    runner.environment = environment

def elastic_receiver(args, manifests):
    path = args.release / "tp8_file_consumer_runner" / "run.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != RUNNER_SHA:
        raise ValueError("unrecognized companion B1 receiver")
    spec = importlib.util.spec_from_file_location("minimax_b1_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    bind_elastic(runner, args)
    options = argparse.Namespace(**vars(args))
    options.v5 = args.release / "minimax-native-pd-waves-v5.tar.gz"
    options.consumer = args.release / "tp8_file_consumer_v1" / "tp8-file-consumer-v1.tar.gz"
    options.manifest = manifests
    options.sealed = args.sealed / "requests.jsonl"
    options.port = 31080
    runner.run(options)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "model", "sealed", "capture"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("sglang-python", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--phase", choices=("prefill", "preflight", "decode", "sequential"))
    parser.add_argument("--rid", nargs=3, metavar=("RID1", "RID2", "RID3"))
    parser.add_argument("--decode-graph", action="store_true", help="enable full B1 graph capture for both arms")
    parser.add_argument("--devices")
    parser.add_argument("--context", type=int)
    parser.add_argument("--mem-fraction", type=float, default=0.94)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--elastic-config", type=Path, help="PR 14 MiniMax elastic config for the import arm")
    args = parser.parse_args()
    phase = args.phase or ("sequential" if args.execute else "preflight")
    if args.execute and phase == "preflight":
        parser.error("--execute conflicts with --phase preflight")
    args.execute = phase != "preflight"
    count = 4 if phase == "prefill" else 8
    args.devices = args.devices or ",".join(map(str, range(count)))
    devices = args.devices.split(",")
    if len(devices) != count or len(set(devices)) != count or not all(x.isdecimal() for x in devices):
        parser.error(f"provide {count} distinct allocated device indices")
    if phase != "prefill":
        if not args.sglang_python or not args.out or not args.context:
            parser.error("receiver requires --sglang-python, --out and --context")
        if args.out.exists():
            parser.error("receiver output must be fresh")
    if args.decode_graph and not args.elastic_config:
        parser.error("--decode-graph requires --elastic-config")
    if not args.capture.exists():
        if phase not in ("prefill", "sequential"):
            parser.error("this phase requires an existing SSD capture")
        producer = args.release / "tp4_prefill_v2d" / "multi_produce.py"
        subprocess.run([sys.executable, producer, "--sealed", args.sealed,
                        "--model", args.model, "--graph", args.release,
                        "--out", args.capture, "--mem-fraction-static", str(args.mem_fraction)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices[:4])), check=True)
    manifests = committed(args.capture, args.rid)
    if phase == "prefill":
        for manifest in manifests:
            print(manifest)
        return
    if args.elastic_config:
        elastic_receiver(args, manifests)
        return
    command = [sys.executable, args.release / "tp8_file_consumer_runner" / "run.py",
               "--v5", args.release / "minimax-native-pd-waves-v5.tar.gz",
               "--consumer", args.release / "tp8_file_consumer_v1" / "tp8-file-consumer-v1.tar.gz",
               "--sealed", args.sealed / "requests.jsonl", "--model", args.model,
               "--sglang-python", args.sglang_python, "--context", str(args.context),
               "--mem-fraction", str(args.mem_fraction), "--out", args.out]
    for manifest in manifests:
        command.extend(["--manifest", manifest])
    if args.execute:
        command.append("--execute")
    subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.devices), check=True)


if __name__ == "__main__":
    main()
