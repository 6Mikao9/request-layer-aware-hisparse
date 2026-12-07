"""Plan and qualify one sealed V4 Open-SWE request with separate same-TP services."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmarks.project_open_swe import SOURCE, REV, sha, token_hash
from benchmarks.recode_open_swe import obj_hash
from benchmarks.vllm_dsv4_model_preflight import LOCK
from benchmarks.vllm_hma_roundtrip import service, wait_idle


def read(path):
    return json.loads(path.read_bytes())


def sample(pack, model, revision, wanted):
    mf = read(pack / "manifest.json")
    if ((mf["source"], mf["revision"], mf["family"], mf["model_revision"])
            != (SOURCE, REV, "dsv4", revision) or mf["truncation"]
            or not mf["generation_prompt"] or mf["reserve_output_tokens"] != 513):
        raise ValueError("wrong target-native Open-SWE seal")
    pins = mf["tokenizer_files"]
    if ("tokenizer.json" not in pins or "config.json" not in pins or obj_hash(pins) != mf["tokenizer_sha256"]
            or any(sha(model / k) != h for k, h in pins.items())):
        raise ValueError("tokenizer files differ from V4 seal")
    workload = pack / "requests.jsonl"
    if sha(workload) != mf["workload_sha256"] or sha(pack / "boundaries.jsonl") != mf["boundaries_sha256"]:
        raise ValueError("changed Open-SWE data or boundaries")
    with workload.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["input_sha256"] == wanted:
                ids = r["input_ids"]
                if (r["split"] != "validation" or not ids or any(type(t) is not int or t < 0 for t in ids)
                        or r["input_tokens"] != len(ids) or token_hash(ids) != wanted
                        or r["max_new_tokens"] != 512):
                    raise ValueError("invalid target sample")
                return r
    raise ValueError("fixed sample digest absent from sealed pack")


def certify(result, cache_mode, tp=8):
    outputs = result["completions"]
    if (result["mode"] != "qualify" or result["cache_mode"] != cache_mode
            or result.get("tp", 8) != tp
            or result["requests"] != 1 or result["rank_imports"] != tp
            or result["max_tokens"] != 512 or result["ignore_eos"] is not True
            or not 480 <= result["full_batch_graph_steps_per_rank"] <= 512
            or result.get("pure_decode_steps_per_rank") != [512]*tp
            or result.get("steady_graph_steps_after_32_per_rank") != [480]*tp
            or len(outputs) != 1 or len(outputs[0]["decode_tokens"]) != 512
            or outputs[0]["finish"] != "length"
            or cache_mode == "hybrid" and min(result["host_only_layer_rows_per_rank"]) <= 0):
        raise ValueError("incomplete B1 graph, output or restored history")


def validate_tp4_uuids(uuids):
    if not uuids or len(uuids) != 4 or len(set(uuids)) != 4 or any(
        not uuid.startswith("GPU-") for uuid in uuids
    ):
        raise ValueError("TP4 requires four distinct authorized physical GPU UUIDs")


def wait_idle_tp4(timeout, *, uuids):
    deadline = time.monotonic() + timeout
    while True:
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True
        )
        if not set(uuids).intersection(active.split()):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("an authorized TP4 GPU has active compute clients")
        time.sleep(1)


def bind_tp4_devices(uuids):
    validate_tp4_uuids(uuids)
    listing = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    )
    if not set(uuids).issubset(listing.split()):
        raise ValueError("authorized TP4 UUIDs are not visible in the container")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "p", "resident", "hybrid"])
    parser.add_argument("--out", required=True, type=Path)
    for k in ("model", "vllm-source", "weights-manifest", "pack"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--input-sha256")
    parser.add_argument("--host-pool-gib", type=float, default=16)
    parser.add_argument("--tp", type=int, choices=(4, 8))
    parser.add_argument("--gpu-uuids", nargs=4, metavar="GPU_UUID",
                        help="trusted host GPU0–3 UUIDs in rank order, required for TP4")
    parser.add_argument("--allow-output-differences", action="store_true",
                        help="retain accuracy discrepancies and continue measuring performance")
    parser.add_argument("--attempt", type=int, default=1, help="fresh decoder output for a retry")
    a = parser.parse_args()
    if a.attempt < 1 or a.stage in ("plan", "p") and a.attempt != 1:
        parser.error("attempt applies only to D and must be positive")
    os.umask(0o077)
    root = a.out.resolve()
    cli = [sys.executable, "-m"]
    if a.stage == "plan":
        tp = a.tp or 8
        if tp == 4:
            validate_tp4_uuids(a.gpu_uuids)
        elif a.gpu_uuids:
            parser.error("--gpu-uuids applies to TP4")
        if not all((a.pack, a.model, a.weights_manifest, a.vllm_source, a.input_sha256)):
            parser.error("plan requires pack, input digest, model, weights manifest and r29 source")
        model, weights = a.model.resolve(), a.weights_manifest.resolve()
        row = sample(a.pack, model, read(LOCK)["revision"], a.input_sha256)
        from benchmarks.vllm_dsv4_abi import FILES, patched
        from benchmarks.vllm_hma_wave_overlay import patch_source
        for name, path in FILES.items():
            patched(name, (a.vllm_source / path).read_bytes())
        patch_source((a.vllm_source / "v1/core/sched/scheduler.py").read_bytes())
        subprocess.run(cli + ["benchmarks.vllm_dsv4_model_preflight", "--model", str(model),
            "--weights-manifest", str(weights), "--vllm-source", str(a.vllm_source),
            "--out", str(root), "--host-pool-gib", str(a.host_pool_gib), "--tp", str(tp)], check=True)
        (root / "sample.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        seal = {f: sha(root / f) for f in ("sample.jsonl", "resident-argv.json", "hybrid-argv.json", "inventory.json")}
        (root / "b1.json").write_text(json.dumps(dict(model=str(model), weights=str(weights),
            weights_sha256=sha(weights), input_sha256=a.input_sha256, files=seal, tp=tp,
            gpu_uuids=a.gpu_uuids)))
        return
    plan = read(root / "b1.json")
    tp = plan.get("tp", 8)
    if tp not in (4, 8) or (a.tp is not None and a.tp != tp):
        raise ValueError("stage TP differs from the sealed B1 plan")
    if tp == 4:
        validate_tp4_uuids(a.gpu_uuids)
        if a.gpu_uuids != plan.get("gpu_uuids"):
            raise ValueError("stage GPU UUIDs differ from the sealed B1 plan")
    elif a.gpu_uuids:
        parser.error("--gpu-uuids applies to TP4")
    if any(sha(root / f) != h for f, h in plan["files"].items()) or sha(Path(plan["weights"])) != plan["weights_sha256"]:
        raise ValueError("changed immutable B1 plan")
    common = ["--model", plan["model"], "--weights-manifest", plan["weights"]]
    fixed = ["--output-policy", "fixed-512"]
    shared = ["--served-model", "v4-flash"]
    pdir = root / "p"
    cohort = pdir / "cohort.json"
    if a.stage == "p":
        mod = "benchmarks.vllm_hma_batch_producer"
        target = pdir
        launch = [mod, "launch", *common, "--tp", str(tp), "--reference-mode", "native-continuation",
                  "--cross-check-first", "--cross-check-method", "original-prompt",
                  "--workload", str(root / "sample.jsonl"), "--argv", str(root / "resident-argv.json")]
        client = [mod, "capture", *shared]
    else:
        if tp == 4 and read(pdir / "b1-producer.json") != dict(
            tp=tp, gpu_uuids=a.gpu_uuids, cohort_sha256=sha(cohort)
        ):
            raise ValueError("producer evidence differs from the sealed TP4 allocation or cohort")
        entry, = read(cohort)
        if read(Path(entry["capture"]) / "job.json")["tp"] != tp:
            raise ValueError("B1 requires a native P capture at the sealed TP size")
        if token_hash(read(Path(entry["input_ids"]))) != plan["input_sha256"]:
            raise ValueError("certified P cohort differs from fixed sample")
        mod = "benchmarks.vllm_hma_wave"
        flags = ["--cohort", str(cohort), "--batch", "1", "--mode", "qualify"]
        target = root / (a.stage if a.attempt == 1 else f"{a.stage}-{a.attempt}")
        launch = [mod, "launch", *flags, *common, "--argv", str(root / (a.stage + "-argv.json"))]
        if a.stage == "hybrid":
            launch += ["--v4-hybrid-overlay"]
        client = [mod, "run", *shared, *flags]
    if target.exists():
        raise ValueError("stage output already exists; retain it and select the next stage")
    os.environ["VLLM_DSV4_PD_ABI"] = "resident-sm80" if a.stage != "hybrid" else "c4-v1"
    idle_check = wait_idle
    if tp == 4:
        bind_tp4_devices(a.gpu_uuids)
        idle_check = partial(wait_idle_tp4, uuids=a.gpu_uuids)
        cli = ["numactl", "--cpunodebind=0", "--membind=0", *cli]
    idle_check(1)
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="1", VLLM_USE_BREAKABLE_CUDAGRAPH="1")
    tail = ["--out", str(target), *fixed]
    if a.allow_output_differences:
        tail.append("--allow-output-differences")
    with service(cli + launch + tail + ["--execute"], "http://127.0.0.1:8000",
                 root / (target.name + ".log"), 3600, wait_for_idle=idle_check):
        subprocess.run(cli + client + tail, check=True)
    if a.stage == "p" and tp == 4:
        (pdir / "b1-producer.json").write_text(json.dumps(dict(
            tp=tp, gpu_uuids=a.gpu_uuids, cohort_sha256=sha(cohort))))
    if a.stage != "p":
        completed = target / "complete.json"
        if not completed.exists() and a.allow_output_differences:
            completed = target / "performance-complete.json"
        result = read(completed)
        certify(result, a.stage, tp)
        output, = result["completions"]
        if output["sha"] != plan["input_sha256"]:
            raise ValueError("completion belongs to a different sample")
        accurate = completed.name == "complete.json"
        (target / ("b1-qualified.json" if accurate else "b1-performance.json")).write_text(json.dumps(dict(
            mode=a.stage, input_sha256=output["sha"], suffix_sha256=token_hash(output["decode_tokens"]),
            result_sha256=sha(completed), output_matches_reference=accurate,
            exited=True, tp=tp, gpu_uuids=a.gpu_uuids,
            graph_steps_per_rank=result["full_batch_graph_steps_per_rank"],
            steady_graph_steps_per_rank=480)))


if __name__ == "__main__":
    main()
