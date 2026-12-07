"""GLM-5.1 sequential resident reference, native P export and A/B/D/E full-graph D waves."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from benchmarks.minimax_steady_window import OUTPUT, WARM


REVISION = "4665456d640bdad1661ac3123c976ca71db7c800"
MODEL_SHA = "dd74db6ff43820ef256833284621f509fe987a6860808bd27d2f1ccc404dcc7b"
INDEX_SHA = "5c45507e033416ac3f9184d8b7dfe7b2ce4cd747c8756c90bb0683934a31f9d5"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(x):
    return json.dumps(x, separators=(",", ":"), allow_nan=False).encode()


def save(path, obj):
    with path.open("xb") as f:
        f.write(compact(obj))


def freeze(requests, wave, revision, batch, lo, hi):
    if not revision or batch < 1 or not 0 < lo < hi:
        raise ValueError("invalid wave geometry")
    rows = []
    seen = set()
    inputs = set()
    with requests.open("rb") as src:
        for line in src:
            r = json.loads(line)
            ids = r["input_ids"]
            if (
                r.get("split") not in ("validation", "holdout")
                or not lo <= len(ids) < hi
            ):
                continue
            tag = r["source_tag"]
            if (
                not tag
                or tag in seen
                or not all(type(i) is int and i >= 0 for i in ids)
            ):
                continue
            h = sha(compact(ids))
            if h in inputs:
                continue
            inputs.add(h)
            seen.add(tag)
            rows.append(
                {
                    "rid": "glm51-" + sha(compact([revision, h]))[:32],
                    "input_ids": ids,
                    "input_sha256": h,
                    "source_tag": tag,
                    "bootstrap_room": len(rows) + 1,
                }
            )
            if len(rows) == batch:
                break
    if len(rows) != batch:
        raise ValueError(
            f"found {len(rows)} distinct intact validation requests; requested {batch}"
        )
    wave.parent.mkdir(parents=True, exist_ok=True)
    save(wave, {"schema": "glm51-pd-wave-v1", "revision": revision, "requests": rows})


def launch(a, w):
    from benchmarks.virtual_pd_dsa_server import verify
    from runtime.virtual_pd_glm51_wave import verify as verify_graph

    args = a.server_args[1:] if a.server_args[:1] == ["--"] else a.server_args
    owned = {
        "--model-path",
        "--tp-size",
        "--dp-size",
        "--disaggregation-mode",
        "--max-running-requests",
        "--enable-hisparse",
        "--cuda-graph-config",
        "--disable-overlap-schedule",
        "--disable-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--max-total-tokens",
        "--cuda-graph-bs",
        "--cuda-graph-max-bs",
        "--stream-interval",
        "--skip-tokenizer-init",
        "--port",
        "--skip-server-warmup",
        "--disable-radix-cache",
    }
    if any(s.partition("=")[0] in owned or s.startswith("--cuda-graph-") for s in args):
        raise ValueError("caller overrides a frozen role, batch, graph or overlap flag")
    n = len(w["requests"])
    if not 128 <= a.steps <= OUTPUT - WARM - 2 or bool(a.elastic_config) != (
        a.role in ("D", "E")
    ):
        raise ValueError("invalid steady steps or arm policy")
    if a.elastic_config:
        from runtime.elastic_config import parse

        policy = parse(json.loads(a.elastic_config.read_bytes()))
        if (
            policy.model != "dsa"
            or policy.mode != {"D": "steady", "E": "smooth"}[a.role]
        ):
            raise ValueError("wrong GLM D policy")
    if a.role in ("B", "D", "E") and not any(
        s.partition("=")[0] == "--hisparse-config" for s in args
    ):
        raise ValueError("supply the same native HiSparse configuration to B/D/E")
    if a.role in ("P", "A", "ref") and any(
        s.partition("=")[0] == "--hisparse-config" for s in args
    ):
        raise ValueError("resident role received HiSparse parameters")
    cfg = (a.model / "config.json").read_bytes()
    weights = (a.model / "model.safetensors.index.json").read_bytes()
    if w["revision"] != REVISION or sha(cfg) != MODEL_SHA or sha(weights) != INDEX_SHA:
        raise ValueError(
            "checkpoint revision, config or weight index differs from the fixed GLM-5.1 target"
        )
    if a.execute:
        for filename in set(json.loads(weights)["weight_map"].values()):
            if not (a.model / filename).is_file():
                raise FileNotFoundError(filename)
    model = json.loads(cfg)
    if (
        model.get("model_type") != "glm_moe_dsa"
        or model.get("num_hidden_layers") != 78
        or model.get("kv_lora_rank") != 512
        or model.get("qk_rope_head_dim") != 64
        or model.get("index_head_dim") != 128
    ):
        raise ValueError("requires target GLM-5.1 78-layer MLA configuration")
    common = [
        "--model-path",
        str(a.model.resolve()),
        "--tp-size",
        "8",
        "--dp-size",
        "1",
        "--port",
        str(a.port),
        "--max-running-requests",
        str(n),
        "--skip-tokenizer-init",
        "--skip-server-warmup",
        "--disable-radix-cache",
        "--cuda-graph-config",
        json.dumps(
            {
                "decode": {"backend": "full", "bs": [n]},
                "prefill": {"backend": "disabled"},
            }
        ),
        *args,
    ]
    if a.sm80_kernels:
        from runtime.compat.glm51_sm80 import sources

        for name, raw in sources().items():
            if (a.sm80_kernels / (name + ".py")).read_bytes() != raw:
                raise ValueError("SM80 runtime artifact differs")
        for flag in (
            "--attention-backend",
            "--dsa-prefill-backend",
            "--dsa-decode-backend",
            "--kv-cache-dtype",
            "--page-size",
        ):
            if any(arg.partition("=")[0] == flag for arg in args):
                raise ValueError("the SM80 adapter owns " + flag)
        common.extend(
            [
                "--page-size",
                "64",
                "--attention-backend",
                "dsa",
                "--dsa-prefill-backend",
                "flashmla_sparse",
                "--dsa-decode-backend",
                "flashmla_sparse",
                "--kv-cache-dtype",
                "bfloat16",
            ]
        )
    if a.role == "ref":
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.glm51_sm80_ref" if a.sm80_kernels else "sglang.launch_server",
            *common,
        ]
    else:
        opts = [
            "--role",
            "prefill" if a.role == "P" else "decode",
            "--overlap",
            "--revision",
            w["revision"],
            "--root",
            str(a.root.resolve()),
        ]
        if a.role == "A":
            opts += ["--resident-decode"]
        if a.elastic_config:
            opts += ["--hisparse-elastic-config", str(a.elastic_config.resolve())]
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.virtual_pd_dsa_server",
            *opts,
            "--",
            *common,
        ]
    if a.preflight_source:
        if a.sm80_kernels:
            from runtime.compat.glm51_sm80 import verify as verify_ports

            verify_ports(a.preflight_source)
        verify(a.preflight_source)
        verify_graph(a.preflight_source)
        if a.elastic_config:
            from runtime.elastic_device import verify_digests

            bad = {
                k: v for k, v in verify_digests(a.preflight_source).items() if v != "ok"
            }
            if bad:
                raise ValueError(f"elastic pins differ: {bad}")
        if a.role != "ref":
            subprocess.run(
                cmd[:3] + ["--preflight-source", str(a.preflight_source)] + cmd[3:],
                check=True,
            )
    print(json.dumps(cmd), flush=True)
    if not a.execute:
        return
    env = dict(os.environ)
    for k in (
        "GLM51_PD_WAVE",
        "GLM51_PD_WAVE_SHA",
        "GLM51_PD_RECEIPTS",
        "GLM51_PD_STEPS",
    ):
        env.pop(k, None)
    env.pop("GLM51_SM80_KERNELS", None)
    if a.sm80_kernels:
        env.update(
            GLM51_SM80_KERNELS=str(a.sm80_kernels.resolve()),
            SGLANG_FP8_PAGED_MQA_LOGITS_TORCH="1",
            SGLANG_DISABLE_DSA_INDEXER_FUSION="1",
        )
    if a.role in ("A", "B", "D", "E"):
        if a.receipts is None:
            raise ValueError("D workers require a fresh --receipts directory")
        a.receipts.mkdir(parents=True, exist_ok=False)
        env.update(
            GLM51_PD_WAVE=str(a.wave.resolve()),
            GLM51_PD_WAVE_SHA=sha(a.wave.read_bytes()),
            GLM51_PD_RECEIPTS=str(a.receipts.resolve()),
            GLM51_PD_STEPS=str(a.steps),
        )
    os.execve(sys.executable, cmd, env)


def body(w, role):
    rows = w["requests"]
    data = {
        "input_ids": [r["input_ids"] for r in rows],
        "rid": [r["rid"] for r in rows],
        "sampling_params": {
            "max_new_tokens": 1 if role == "P" else OUTPUT,
            "temperature": 0,
            "ignore_eos": True,
        },
    }
    if role != "ref":
        data.update(
            bootstrap_host=["2.2.2.2"] * len(rows),
            bootstrap_room=[r["bootstrap_room"] for r in rows],
        )
    return data


def verify_d(w, rank_rows, reference, results, role):
    if len(results) != len(w["requests"]):
        raise ValueError("incomplete wave")
    if len(rank_rows) != 8 or len({r["gpu_uuid"] for r in rank_rows}) != 8:
        raise ValueError("requires eight distinct rank receipts")
    for rank, r in enumerate(rank_rows):
        if (
            r["rank"] != rank
            or not r["native_overlap"]
            or r["hisparse"] != (role != "A")
            or r["real_B"] != len(results)
            or r["returned_graphs"] not in (OUTPUT - 1, OUTPUT)
            or r["start_ordinal"] != WARM + 1
            or r["stop_ordinal_exclusive"] - r["start_ordinal"] < 128
            or r["returned_graphs"] != rank_rows[0]["returned_graphs"]
            or any(
                not math.isfinite(r[k]) or r[k] <= 0
                for k in ("cuda_elapsed_ms", "host_elapsed_ms")
            )
            or r["stop_ordinal_exclusive"] != rank_rows[0]["stop_ordinal_exclusive"]
        ):
            raise ValueError("wrong native mode, actual graph batch or steady window")
        if r["outputs"] != reference or r["outputs"] != results:
            raise ValueError(
                "restored greedy suffix differs from independent resident continuation"
            )
    if any("sm80_kernel_capture" in r for r in rank_rows):
        if not all(
            r.get("sm80_kernel_capture", {}).get("sparse_mla") for r in rank_rows
        ) or not any(r["sm80_kernel_capture"]["paged_index"] for r in rank_rows):
            raise ValueError("missing real captured SM80 sparse MLA or index dispatch")
    return {
        "role": role,
        "actual_batch": len(results),
        "steady_cuda_tokens_per_s": len(results)
        * 1000
        * (rank_rows[0]["stop_ordinal_exclusive"] - rank_rows[0]["start_ordinal"])
        / max(r["cuda_elapsed_ms"] for r in rank_rows),
        "outputs": results,
        "ranks": rank_rows,
    }


def send(a, w):
    data = body(w, a.role)
    query = Request(
        a.url.rstrip("/") + "/generate",
        compact(data),
        {"Content-Type": "application/json"},
    )
    with urlopen(query, timeout=7200) as response:
        rr = json.load(response)
    if not isinstance(rr, list):
        rr = [rr]
    rows = w["requests"]
    if len(rr) != len(rows):
        raise ValueError("incomplete HTTP response")
    outputs = []
    for item, q in zip(rr, rows):
        rid = q["rid"]
        meta = item["meta_info"]
        if meta["id"] != rid or meta["prompt_tokens"] != len(q["input_ids"]):
            raise ValueError("wrong HTTP request identity")
        if a.role == "P":
            manifest = json.loads((a.root / (sha(rid.encode()) + ".json")).read_bytes())
            ids = item["output_ids"]
            if len(ids) != 1 or type(ids[0]) is not int:
                raise ValueError("producer did not return its sampled boundary token")
            if len(manifest) != 8 or any(
                r["identity"][:6] != [1, w["revision"], i, 8, rid, len(q["input_ids"])]
                or r["identity"][-1] != ids[0]
                for i, r in enumerate(manifest)
            ):
                raise ValueError("incomplete TP8 P capture")
        else:
            ids = item["output_ids"]
            if (
                len(ids) != meta["completion_tokens"]
                or len(ids) != OUTPUT
                or any(type(t) is not int for t in ids)
            ):
                raise ValueError(
                    "token-only server did not return P boundary and 512 real D outputs"
                )
            outputs.append(
                {
                    "rid": rid,
                    "count": OUTPUT,
                    "decode_count": OUTPUT - 1,
                    "first": ids[0],
                    "sha256": sha(compact(ids[1:])),
                }
            )
    proof = {"role": a.role, "outputs": outputs}
    if a.role not in ("P", "ref"):
        ref = json.loads(a.reference.read_bytes())
        if ref["role"] != "ref" or ref["wave_sha256"] != sha(a.wave.read_bytes()):
            raise ValueError("independent reference does not match the wave")
        paths = [a.receipts / f"steady-{r}.json" for r in range(8)]
        deadline = time.monotonic() + 90
        while not all(p.is_file() for p in paths):
            if time.monotonic() >= deadline:
                raise TimeoutError("missing steady rank receipt")
            time.sleep(0.2)
        proof = verify_d(
            w,
            [json.loads(p.read_bytes()) for p in paths],
            ref["outputs"],
            outputs,
            a.role,
        )
        for q, o in zip(rows, outputs):
            key = sha(q["rid"].encode())
            manifest = json.loads((a.root / (key + ".json")).read_bytes())
            for rank in range(8):
                r = json.loads((a.receipts / f"{key}.{rank}.json").read_bytes())
                if (
                    r["rid"] != q["rid"]
                    or r["rank"] != rank
                    or r["token"] != o["first"]
                    or r["shard"] != manifest[rank]["sha256"]
                    or r["layers"] != 78
                    or r["verified_bytes"] <= 0
                ):
                    raise ValueError("invalid native readback")
    save(a.out, {**proof, "wave_sha256": sha(a.wave.read_bytes())})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sm80 = sub.add_parser("prepare-sm80")
    sm80.add_argument("--out", type=Path, required=True)
    policy = sub.add_parser("policy")
    policy.add_argument("--out", type=Path, required=True)
    policy.add_argument("--level", type=int, default=0)
    policy.add_argument("--fixed", action="store_true")
    f = sub.add_parser("freeze")
    for k in ("requests", "wave"):
        f.add_argument("--" + k, type=Path, required=True)
    f.add_argument("--revision", required=True)
    f.add_argument("--batch", type=int, required=True)
    f.add_argument("--min", type=int, required=True)
    f.add_argument("--max-exclusive", type=int, required=True)
    for action in ("launch", "send"):
        s = sub.add_parser(action)
        s.add_argument("--wave", type=Path, required=True)
        s.add_argument("--root", type=Path, required=True)
        s.add_argument(
            "--role", choices=["ref", "P", "A", "B", "D", "E"], required=True
        )
        s.add_argument("--receipts", type=Path)
        if action == "launch":
            s.add_argument("--model", type=Path, required=True)
            s.add_argument("--port", type=int, default=30000)
            s.add_argument("--steps", type=int, default=256)
            s.add_argument("--elastic-config", type=Path)
            s.add_argument("--execute", action="store_true")
            s.add_argument(
                "--sm80-kernels",
                type=Path,
                help="prepared GLM5.2-derived SM80 Triton kernels",
            )
            s.add_argument("--preflight-source", type=Path)
            s.add_argument("server_args", nargs=argparse.REMAINDER)
        else:
            s.add_argument("--url", default="http://127.0.0.1:30000")
            s.add_argument("--reference", type=Path)
            s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    if a.action == "prepare-sm80":
        from runtime.compat.glm51_sm80 import prepare

        return prepare(a.out)
    if a.action == "policy":
        from runtime.elastic_config import parse

        template = (
            Path(__file__).resolve().parents[1]
            / "runtime/fixtures/elastic/glm51_quant_steady.json"
        )
        common = json.loads(template.read_bytes())
        common["controller"]["initial_level"] = a.level
        common["features"] = {"stale_hits": False}
        if a.fixed:
            common["controller"].update(min_level=a.level, max_level=a.level)
            common["memory"]["precapture_levels"] = [a.level]
        pair = {
            arm: {**common, "mode": mode}
            for arm, mode in (("D", "steady"), ("E", "smooth"))
        }
        for cfg in pair.values():
            parse(cfg).resolve(range(78))
        a.out.mkdir(parents=True, exist_ok=False)
        for arm, cfg in pair.items():
            save(a.out / (arm + ".json"), cfg)
        return
    if a.action == "freeze":
        return freeze(a.requests, a.wave, a.revision, a.batch, a.min, a.max_exclusive)
    w = json.loads(a.wave.read_bytes())
    if w["schema"] != "glm51-pd-wave-v1":
        raise ValueError("unknown wave schema")
    if (
        a.action == "send"
        and a.role not in ("P", "ref")
        and (not a.receipts or not a.reference)
    ):
        p.error("D verification requires --receipts and --reference")
    (launch if a.action == "launch" else send)(a, w)


if __name__ == "__main__":
    main()
