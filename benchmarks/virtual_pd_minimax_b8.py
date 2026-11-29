"""One TP8 MiniMax eight-request full graph qualification from existing TP4 SSD capture."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

if __package__:
    from .virtual_pd_minimax import REPO
else:
    from virtual_pd_minimax import REPO

GRAPH_BUNDLE_SHA = "5ee673a7b9759a758570aadc44dca9de98484c62373f21e28d28fc899e44df4c"


def configure(base, config, devices):
    stock_command = base.command
    stock_environment = base.environment

    def command(options, arm):
        upstream = stock_command(options, arm)
        upstream = upstream[upstream.index("--model-path"):]
        return [sys.executable, "-u", "-m", "runtime.launch", "--hisparse-elastic-config",
                str(config), "--sm80-bf16-projections", "--", *upstream]

    def environment(*args):
        env = stock_environment(*args)
        env.update(CUDA_VISIBLE_DEVICES=devices, HISPARSE_MINIMAX_FILE_HANDOFF="b8")
        env["PYTHONPATH"] = str(REPO) + os.pathsep + env["PYTHONPATH"]
        return env

    base.command = command
    base.environment = environment


def select_wave(original, selected):
    def manifests(root, n):
        ledger = (root / "completed.jsonl").read_bytes().splitlines()
        all_paths = original(root, len(ledger))
        by_id = {path.parent.name: path for path in all_paths}
        if len(selected) != n or len(set(selected)) != n or set(selected) - by_id.keys():
            raise ValueError("select eight distinct request IDs from the producer ledger")
        return [by_id[rid] for rid in selected]
    return manifests


def compare_reference(out, reference):
    def tokens(directory):
        wave = json.loads((directory / "wave.json").read_bytes())
        results = json.loads((directory / "private-response.json").read_bytes())
        if len(wave) != 8 or len(results) != 8:
            raise ValueError("incomplete B8 response")
        values = {}
        for entry, result in zip(wave, results):
            meta = result["meta_info"]
            ids = [item[1] for item in meta["output_token_logprobs"]]
            if meta["id"] != entry["rid"] or len(ids) != 8 or ids[0] != entry["first"]:
                raise ValueError("wrong request or boundary token in response")
            values[entry["sha"]] = ids
        if len(values) != 8:
            raise ValueError("duplicate response identity")
        return values

    plan = json.loads((reference / "plan.json").read_bytes())
    proof = json.loads((reference / "complete.json").read_bytes())
    if "elastic_kv.launch" not in plan["cmd"] or proof["actual_graph_replay"]["returned_replays"] != 56:
        raise ValueError("reference must be a completed stock graph wave")
    if tokens(out) != tokens(reference):
        raise ValueError("stock and candidate greedy output IDs differ")
    (out / "stock-comparison.json").write_text(json.dumps({"requests": 8, "matching_token_ids": 64}))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "capture", "sealed", "model", "sglang-python", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    arm = p.add_mutually_exclusive_group(required=True)
    arm.add_argument("--elastic-config", type=Path)
    arm.add_argument("--stock", action="store_true")
    p.add_argument("--reference", type=Path, help="compare every generated ID with a completed stock B8 directory")
    p.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    p.add_argument("--rid", nargs=8)
    p.add_argument("--port", type=int, default=31118)
    p.add_argument("--physical-rows", type=int)
    p.add_argument("--mem-fraction", type=float, default=.94)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    devices = a.devices.split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or not all(i.isdecimal() for i in devices):
        p.error("provide eight distinct allocated device indices")
    archive = a.release / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != GRAPH_BUNDLE_SHA:
        raise ValueError("wrong graph qualification bundle")
    with tempfile.TemporaryDirectory() as work:
        with tarfile.open(archive) as bundle:
            bundle.extractall(work, filter="data")
        sys.path.insert(0, work)
        spec = importlib.util.spec_from_file_location("minimax_graph_b8", Path(work) / "run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        # The historical B8 receiver derives a tiny physical pool from the eight
        # inputs when no quota is passed. Its None path uses live SGLang sizing.
        if a.physical_rows is None:
            runner.cohort.physical_rows = lambda entries: None
        os.environ["CUDA_VISIBLE_DEVICES"] = a.devices
        if a.elastic_config:
            configure(runner.base, a.elastic_config.resolve(strict=True), a.devices)
        if a.rid:
            runner.cohort.manifests = select_wave(runner.cohort.manifests, a.rid)
        sys.argv = ["run.py", "--expected-n", "8", "--imports", str(a.capture.resolve()),
                    "--model", str(a.model.resolve()), "--sealed", str(a.sealed.resolve() / "requests.jsonl"),
                    "--sglang-python", str(a.sglang_python.resolve()), "--out", str(a.out.resolve()),
                    "--v5", str(a.release / "minimax-native-pd-waves-v5.tar.gz"),
                    "--consumer", str(a.release / "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz"),
                    "--port", str(a.port), "--mem-fraction", str(a.mem_fraction)]
        if a.physical_rows is not None:
            sys.argv += ["--physical-rows", str(a.physical_rows)]
        if a.execute:
            sys.argv.append("--execute")
        runner.main()
        if a.execute:
            proof = json.loads((a.out / "complete.json").read_bytes())
            if (proof["actual_graph_replay"]["returned_replays"] != 56
                    or proof["import_readbacks"] != 64 or proof["actual_B"] != 8):
                raise RuntimeError("TP8 B8 graph qualification failed")
            if a.reference:
                compare_reference(a.out, a.reference)


if __name__ == "__main__":
    main()
