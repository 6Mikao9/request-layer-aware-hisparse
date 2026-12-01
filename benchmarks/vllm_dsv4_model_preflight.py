"""Check an original DeepSeek V4 Flash mount and produce matched native service argv."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from benchmarks.vllm_dsv4_pd import check_source, family


LOCK = Path(__file__).with_name("dsv4_flash_original_lock.json")


LOADER_PINS = {
    "models/deepseek_v4/__init__.py": "1d6e45ee635044f377be27ecef7a9d553f648c85ecfec138ce26752a74ec7503",
    "models/deepseek_v4/quant_config.py": "6fdd20b617640741a19643f893b9b8a31d390b0ccb04d322ece29f57ff8290c9",
    "models/deepseek_v4/nvidia/model.py": "5e98f208229f19b5153c3c7d041da90fc4642260a3f2b474d4a4cc03c2f420ad",
    "model_executor/layers/quantization/mxfp4.py": "53823d8ce73750d59638daccdcfba44619eeea10bd1cc5fd4534a038fbcd375f",
    "model_executor/layers/quantization/fp8.py": "4356cc94546b225259e35a5d7073af994c7238d1f8c6c811e08ec592b54465ef",
    "model_executor/layers/fused_moe/oracle/mxfp4.py": "8aa4c18a82cf73cf12d90d7c73ca6dc457ac9eff76061dd6fc367f8bdafc7e7d",
    "model_executor/layers/fused_moe/experts/marlin_moe.py": "f00460310b033bcb84644677e16af83773464f026c0dad15bcfe25bd28b39745",
}


def verify_loader(root):
    for name, digest in LOADER_PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("unrecognized V4 model loader: " + name)


def inventory(root, lock, weights=None):
    files = {w["filename"]: w for w in lock["weights"]}
    for name, w in files.items():
        if (root / name).stat().st_size != w["bytes"]:
            raise ValueError("weight size differs: " + name)
    for meta in lock["assets"]:
        raw = (root / meta["filename"]).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if len(raw) != meta["bytes"] or blob != meta["git_blob_sha1"]:
            raise ValueError("original metadata differs: " + meta["filename"])
    index = (root / "model.safetensors.index.json").read_bytes()
    mapping = json.loads(index)["weight_map"]
    if set(mapping.values()) != set(files):
        raise ValueError("incomplete weight index")
    if weights:
        sealed = json.loads(weights.read_bytes())
        if sealed["index_sha256"] != hashlib.sha256(index).hexdigest() or sorted(
            sealed["shards"], key=lambda w: w["filename"]
        ) != sorted(files.values(), key=lambda w: w["filename"]):
            raise ValueError("attested checkpoint differs from original locked weights")
    return dict(
        repo=lock["repository"],
        revision=lock["revision"],
        shards=len(files),
        shard_bytes=sum(w["bytes"] for w in files.values()),
        index_entries=len(mapping),
        original_metadata_verified=True,
        weight_hash_manifest_verified=bool(weights),
    )


def local_resources(output_parent, host_pool_gib):
    requested = int(host_pool_gib * (1 << 30))
    report = {
        "requested_shared_host_pool_bytes": requested,
        "output_filesystem_free_bytes": shutil.disk_usage(output_parent).free,
    }
    proc = Path("/proc/meminfo")
    if proc.exists():
        available = (
            int(
                next(
                    line.split()[1]
                    for line in proc.read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        report.update(
            host_available_bytes=available,
            r29_host_pool_fits_95pct_available=requested <= available * 0.95,
        )
    cap, used = Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")
    if cap.exists() and used.exists() and cap.read_text().strip() != "max":
        remaining = int(cap.read_text()) - int(used.read_text())
        report.update(
            container_memory_headroom=remaining,
            shared_pool_within_container_headroom=requested <= remaining,
        )
    return report


def make_argv(model, alias, port, host_pool, hot, tp=8):
    if host_pool <= 0 or hot < 512:
        raise ValueError("invalid native C4 HMA sizing")
    base = [
        "vllm",
        "serve",
        str(model),
        "--served-model-name",
        alias,
        "--port",
        str(port),
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(tp),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "fp8",
        "--no-enable-prefix-caching",
    ]
    attention = {"backend": "FLASHMLA_SPARSE_DSV4"}
    resident = base + ["--attention-config", json.dumps(attention)]
    attention["hisparse_config"] = {
        "host_pool_gib": host_pool,
        "device_buffer_size": hot,
    }
    hybrid = base + ["--attention-config", json.dumps(attention)]
    return resident, hybrid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--vllm-source", required=True, type=Path)
    p.add_argument(
        "--weights-manifest",
        type=Path,
        help="existing pd_checkpoint_manifest byte-hash attestation",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--served-model", default="v4-flash")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host-pool-gib", type=float, required=True)
    p.add_argument("--hot", type=int, default=1024)
    p.add_argument("--tp", type=int, choices=(4, 8), default=8)
    a = p.parse_args()
    root = a.model.resolve(strict=True)
    check_source(a.vllm_source)
    verify_loader(a.vllm_source)
    report = inventory(root, json.loads(LOCK.read_bytes()), a.weights_manifest)
    cfg = json.loads((root / "config.json").read_bytes())
    geom = family(cfg)
    if (
        cfg["architectures"] != ["DeepseekV4ForCausalLM"]
        or cfg["num_hidden_layers"] != 43
        or cfg.get("expert_dtype", "fp4") != "fp4"
        or cfg["quantization_config"]["scale_fmt"] != "ue8m0"
    ):
        raise ValueError("not the original FP4/UE8M0 V4 Flash")
    report.update(
        model=str(root),
        layers=geom.layers,
        c4_layers=geom.ratios.count(4),
        c128_layers=geom.ratios.count(128),
        tp=a.tp,
        **{f"mean_storage_bytes_per_tp{a.tp}_rank": report["shard_bytes"] // a.tp},
        model_loaded=False,
        loader_source_sha256=LOADER_PINS,
        expert_backend_policy="auto",
    )
    a.out.mkdir(parents=True, exist_ok=False)
    report["resources"] = local_resources(a.out, a.host_pool_gib)
    r, h = make_argv(root, a.served_model, a.port, a.host_pool_gib, a.hot, a.tp)
    for name, value in (
        ("resident-argv", r),
        ("hybrid-argv", h),
        ("inventory", report),
    ):
        (a.out / (name + ".json")).write_text(json.dumps(value, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
