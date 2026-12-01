"""MiniMax TP4 file capture to matched TP4/TP8 pure decode performance windows."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from benchmarks import virtual_pd_minimax_b8 as frozen
from benchmarks.minimax_resident import MARLIN_FLAG, projection_request
from benchmarks.minimax_steady_window import DECODE_OUTPUT, OUTPUT, WARM, TIMING_END_BOUNDARY, validate_window
from benchmarks import minimax_sgl_selection as selection
from benchmarks.pd_client_cadence import summarize
from benchmarks.sglang_stream_client import sse_data


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tensor_parallel_size(a):
    devices = getattr(a, "devices", "0,1,2,3,4,5,6,7").split(",")
    need(len(devices) in (4, 8) and len(set(devices)) == len(devices)
         and all(v.isdecimal() for v in devices), "expected four or eight distinct devices")
    return len(devices)


def wave_identity(entries, tp):
    need(tp in (4, 8), "unsupported tensor parallel size")
    cohort = [(e["sha"], e["input_sha"]) for e in entries]
    # Preserve the existing TP8 capsule identity. A TP4 wave cannot accidentally
    # match its TP8 reference even when all original prompts are identical.
    payload = cohort if tp == 8 else {"tp_size": tp, "cohort": cohort}
    return digest(json.dumps(payload).encode())


def context_length(lengths, fixed=None):
    required = max(lengths) + OUTPUT
    if fixed is not None:
        need(type(fixed) is int and fixed >= required, "fixed context is shorter than the real prompt and decode budget")
        return fixed
    return ((required + 255) // 128) * 128


def command(base, a, batch):
    need(
        os.environ.get("MM_STEADY_RESIDENCY") != "1" or a.arm in ("D", "E"),
        "MM_STEADY_RESIDENCY=1 requires a MiniMax D/E worker; unset it for A/B",
    )
    cmd = base.command(a, "import")
    tp = tensor_parallel_size(a)
    if "--tp-size" in cmd:
        cmd[cmd.index("--tp-size") + 1] = str(tp)
    else:
        need(tp == 8, "missing pinned tensor parallel launch argument")
    for key, value in {
        "--max-running-requests": str(batch),
        "--decode-log-interval": "2147483647",
        "--cuda-graph-config": json.dumps(
            {
                "decode": {"backend": "full", "bs": [batch]},
                "prefill": {"backend": "disabled"},
            }
        ),
    }.items():
        cmd[cmd.index(key) + 1] = value
    if a.arm != "A":
        pos = cmd.index("--hisparse-config") + 1
        cfg = json.loads(cmd[pos])
        cfg.pop(
            "host_to_device_ratio"
        )  # Use the pinned framework default, not the diagnostic release ratio.
        if getattr(a, "host_ratio", None) is not None:
            need(
                type(a.host_ratio) is int and a.host_ratio >= 1,
                "host ratio must be a positive integer",
            )
            cfg["host_to_device_ratio"] = a.host_ratio
        cmd[pos] = json.dumps(cfg)
    need(
        "--max-total-tokens" not in cmd,
        "formal decode must use native automatic pool sizing",
    )
    need(
        "--disable-overlap-schedule" not in cmd
        and ("--enable-hisparse" in cmd) == (a.arm != "A"),
        "wrong overlap or pool configuration",
    )
    extension = getattr(a, "sm80_marlin_projections", None)
    if extension is not None:
        path = extension.resolve(strict=True)
        need(path.is_file(), "SM80 Marlin extension must be a file")
        projection = [MARLIN_FLAG, str(path)]
        model_arg = cmd.index("--model-path")
        if a.arm == "A":
            need("benchmarks.minimax_resident" in cmd[:model_arg], "expected resident launcher")
            cmd[model_arg:model_arg] = projection
        elif a.arm == "B":
            cmd = [sys.executable, "-u", "-m", "runtime.launch", *projection, "--", *cmd[model_arg:]]
        else:
            bf16_arg = cmd.index("--sm80-bf16-projections")
            need(bf16_arg < model_arg and "runtime.launch" in cmd[:bf16_arg], "expected elastic launcher")
            cmd[bf16_arg:bf16_arg+1] = projection
    if selection.enabled() and "runtime.launch" not in cmd[:cmd.index("--model-path")]:
        raise ValueError("native selection requires the runtime launcher; use the pinned SM80 Marlin extension")
    return cmd


def capture_prefill_chunk(a):
    chunk = getattr(a, "capture_prefill_chunk", None)
    if chunk is not None:
        need(a.arm == "ref" and getattr(a, "capture_native_tp8", False)
             and tensor_parallel_size(a) == 8,
             "--capture-prefill-chunk requires --arm ref --capture-native-tp8 on TP8")
        need(type(chunk) is int and chunk > 0 and chunk % 128 == 0,
             "--capture-prefill-chunk must be a positive multiple of the 128-token page")
    return chunk


def native_reference(a, base, entries, inputs, identity):
    """One ordinary same-TP generation from the sealed prompts, outside timing."""
    from types import SimpleNamespace
    args = SimpleNamespace(**vars(a))
    args.arm = "A"
    cmd = command(base, args, len(entries))
    chunk = capture_prefill_chunk(a)
    if chunk is not None:
        # Use the pinned upstream default when the archived launch omits
        # --max-prefill-tokens. Do not modify the limit or the decode launch.
        limit = int(cmd[cmd.index("--max-prefill-tokens") + 1]) if "--max-prefill-tokens" in cmd else 16384
        need(chunk <= limit, "--capture-prefill-chunk exceeds --max-prefill-tokens")
        need(cmd.count("--chunked-prefill-size") == 1, "unexpected native prefill chunk argument")
        cmd[cmd.index("--chunked-prefill-size") + 1] = str(chunk)
    projection = projection_request(getattr(a, "sm80_marlin_projections", None))
    for flag, value in (("--disaggregation-mode", "decode"), ("--disaggregation-transfer-backend", "fake")):
        i = cmd.index(flag)
        need(cmd[i + 1] == value, "unexpected native role")
        del cmd[i:i + 2]
    out = a.out.resolve()
    env = base.environment(a, a.sglang_python, a.sglang_python, None, out)
    # The independent generation uses the installed unmodified package.
    env.update(PYTHONPATH=os.pathsep.join(map(str, (frozen.REPO, a.sglang_python.resolve()))),
               CUDA_VISIBLE_DEVICES=a.devices)
    env.pop("HISPARSE_MINIMAX_FILE_HANDOFF", None)
    capture = getattr(a, "capture_native_tp8", False)
    if capture:
        root = out / "tp8-capsule"
        root.mkdir()
        base.save(root / "targets.json", [e["rid"] for e in entries])
        env["MM_TP8_NATIVE_CAPTURE"] = str(root)
    else:
        env.pop("MM_TP8_NATIVE_CAPTURE", None)
    plan = {"arm": "ref", "cmd": cmd, "identity": identity, **projection}
    if chunk is not None:
        plan.update(capture_prefill_chunk=chunk, max_prefill_tokens=limit)
    base.save(out / "plan.json", plan)
    if not a.execute:
        return
    body = {"rid": [e["rid"] for e in entries], "input_ids": inputs, "stream": False,
            "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": OUTPUT}}
    if capture:
        body.update(return_logprob=True, logprob_start_len=-1, top_logprobs_num=0)
    with base.service(cmd, env, out / "worker", a.port):
        req = Request(f"http://127.0.0.1:{a.port}/generate", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=7200) as response:
            results = json.load(response)
    if isinstance(results, dict):
        results = [results]
    base.save(out / "private-client-outputs.json", results)
    proofs = []
    for e, r in zip(entries, results):
        ids = r["output_ids"]
        need(r["meta_info"]["completion_tokens"] == OUTPUT
             and r["meta_info"]["prompt_tokens"] == e["length"], "incomplete independent generation")
        proofs.append({"rid": e["rid"], "first": ids[0], "count": len(ids), "decode_count": len(ids)-1,
                       "sha256": digest(json.dumps(ids[1:], separators=(",", ":")).encode())})
    extra = {}
    if capture:
        from benchmarks.minimax_native_tp8_capsule import seal

        extra["tp8_capsule_sha256"] = seal(root, entries, inputs, results, identity)
        entries = [dict(e, first=o["first"]) for e, o in zip(entries, proofs, strict=True)]
    check_client_outputs(results, entries, proofs)
    tp = tensor_parallel_size(a)
    base.save(out / "complete.json", {**extra, **projection, "arm": "ref", "identity": identity, "outputs": proofs,
                                     "tp_size": tp,
                                     "reference_kind": f"ordinary_tp{tp}_prompt_generation"})


def collect(events, entries, steps, arm, tp8_capsule=None, tp_size=8, *, warm=WARM):
    validate_window(warm, steps)
    need(tp_size in (4, 8) and (tp8_capsule is None or tp_size == 8), "wrong TP capture geometry")
    ids = [e["rid"] for e in entries]
    ranks = []
    for rank in range(tp_size):
        rows = [
            json.loads(x)
            for x in (events / f"wave-rank-{rank}.jsonl").read_bytes().splitlines()
        ]
        need(
            [x["event"] for x in rows] == ["ready"] * len(ids) + ["release"]
            and rows[-1]["rids"] == ids
            and all(x["rank"] == rank for x in rows),
            "wrong native release or diagnostic tracing active",
        )
        ready = {r["rid"]: r for r in rows[:-1]}
        need(
            set(ready) == set(ids)
            and len({r["slot"] for r in ready.values()}) == len(ids),
            "wrong request slots",
        )
        r = json.loads((events / f"steady-rank-{rank}.json").read_bytes())
        need(
            r["rank"] == rank
            and r["native_overlap"]
            and r["real_B"] == len(ids)
            and (r["start_ordinal"], r["stop_ordinal_exclusive"])
            == (warm + 1, warm + steps + 1)
            and r.get("timing_end_boundary", TIMING_END_BOUNDARY) == TIMING_END_BOUNDARY
            and r["returned_graphs"] in (OUTPUT - 1, OUTPUT)
            and len(r["outputs"]) == len(ids),
            "unmatched rank evidence",
        )
        for key in ("host_elapsed_ms", "cuda_elapsed_ms"):
            need(math.isfinite(r[key]) and r[key] > 0, "invalid rank clock")
        for e, o in zip(entries, r["outputs"]):
            rid = e["rid"]
            row = ready[rid]
            need(
                row.get("resident" if arm == "A" else "cold") is True
                and row["length"] == e["length"],
                "wrong pool",
            )
            receipt = json.loads(
                (events / rid / f"import-rank-{rank}.json").read_bytes()
            )
            need(receipt.get("tp8_capsule_sha256") == tp8_capsule, "wrong TP8 capsule readback receipt")
            need(
                all(
                    receipt.get(k) == v
                    for k, v in {
                        "rank": rank,
                        "manifest": e["sha"],
                        "rid_sha256": digest(rid.encode()),
                        "rows": e["length"],
                        "readback_layers": 60,
                        "first_token": e["first"],
                    }.items()
                ),
                "wrong KV receipt",
            )
            need(
                (o["rid"], o["first"], o["count"], o["decode_count"])
                == (rid, e["first"], OUTPUT, DECODE_OUTPUT)
                and len(bytes.fromhex(o["sha256"])) == 32,
                "wrong generated output",
            )
        if ranks:
            need(
                r["outputs"] == ranks[0]["outputs"]
                and r["returned_graphs"] == ranks[0]["returned_graphs"],
                "TP ranks disagree",
            )
        ranks.append(r)
    result = {
        "arm": arm,
        "tp_size": tp_size,
        "batch": len(ids),
        "warmup_steps": warm,
        "timing_end_boundary": TIMING_END_BOUNDARY,
        "steps": steps,
        "outputs": ranks[0]["outputs"],
        "rank_clocks_ms": [
            {k: r[k] for k in ("rank", "host_elapsed_ms", "cuda_elapsed_ms")}
            for r in ranks
        ],
    }
    result["capacity_at_release"] = [r["capacity_at_release"] for r in ranks]
    if arm in ("D", "E"):
        proofs = [r["resident_import_proof"] for r in ranks]
        need(all(p == proofs[0] for p in proofs) and proofs[0]["requests"] == len(ids)
             and proofs[0]["positions_per_layer"] == 4 * len(ids), "inconsistent resident import evidence")
        if tp8_capsule:
            for proof in proofs:
                full = proof["tp8_full_readback"]
                need(full["layers"] == proof["layers"]
                     and full["prompt_rows"] == sum(e["length"] for e in entries)
                     and full["compared_kv_rows"] == 2 * len(full["layers"]) * full["prompt_rows"],
                     "incomplete TP8 resident history readback")
        result["resident_import_readback_per_rank"] = proofs
    result["capacity_at_end"] = [r["capacity_at_end"] for r in ranks]
    if any("transition_trace" in r for r in ranks):
        from benchmarks.minimax_window_residency import summarize as summarize_residency
        need(all("transition_trace" in r for r in ranks), "incomplete rank residency receipts")
        result["window_residency"] = summarize_residency(ranks, warm, steps, len(ids))
    result["profile_range"] = ranks[0]["profile_range"]
    need(
        all(r["profile_range"] == result["profile_range"] for r in ranks),
        "mixed profiling modes",
    )
    result["rank_gpu_uuids"] = [r["gpu_uuid"] for r in ranks]
    need(
        len(set(result["rank_gpu_uuids"])) == tp_size,
        "TP ranks did not use the expected distinct GPUs",
    )
    result["common_host_window_ns"] = [
        max(r["host_start_ns"] for r in ranks),
        min(r["host_stop_ns"] for r in ranks),
    ]
    need(
        result["common_host_window_ns"][1] > result["common_host_window_ns"][0],
        "TP windows did not overlap",
    )
    for clock in ("host", "cuda"):
        elapsed = max(r[clock + "_elapsed_ms"] for r in ranks)
        result[clock + "_tokens_per_s"] = 1000 * steps * len(ids) / elapsed
    return result


class GpuClocks:
    """Read board clocks outside the worker and align samples using the host monotonic clock."""

    def __init__(self, devices):
        self.devices = devices.split(",")
        self.samples = []
        self.error = None

    def start(self):
        self.process = subprocess.Popen(
            [
                "stdbuf",
                "-oL",
                "nvidia-smi",
                "--id=" + ",".join(self.devices),
                "--query-gpu=index,uuid,clocks.current.sm,clocks.current.memory",
                "--format=csv,noheader,nounits",
                "--loop-ms=250",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )

        def receive():
            try:
                for line in self.process.stdout:
                    idx, uuid, sm, mem = (part.strip() for part in line.split(","))
                    self.samples.append(
                        (time.perf_counter_ns(), idx, uuid, int(sm), int(mem))
                    )
            except (ValueError, OSError) as exc:
                self.error = str(exc)

        self.reader = threading.Thread(target=receive, daemon=True)
        self.reader.start()
        return self

    def stop(self):
        self.process.terminate()
        self.process.wait(timeout=10)
        self.reader.join(timeout=10)
        self.process.stdout.close()

    def summarize(self, start, end, expected_sm=None):
        need(self.error is None and end > start, "missing aligned clock interval")
        boards = {}
        for idx in self.devices:
            values = [
                (uuid, sm, mem)
                for t, i, uuid, sm, mem in self.samples
                if i == idx and start <= t < end
            ]
            need(
                values and len({uuid for uuid, _, _ in values}) == 1,
                "missing steady-window GPU clock samples",
            )
            sm = [v[1] for v in values]
            mem = [v[2] for v in values]
            need(
                min(sm) > 0
                and min(mem) > 0
                and (expected_sm is None or all(v == expected_sm for v in sm)),
                "invalid clock or requested SM clock mismatch",
            )
            boards[idx] = {
                "uuid": values[0][0],
                "samples": len(sm),
                "sm_mhz": [min(sm), max(sm)],
                "memory_mhz": [min(mem), max(mem)],
            }
        return boards


def sglang_stream(response, entries, steps, clock=time.perf_counter_ns, *, warm=WARM):
    validate_window(warm, steps)
    events = {e["rid"]: [] for e in entries}
    lengths = {e["rid"]: e["length"] for e in entries}
    counts = dict.fromkeys(events, 0)
    tokens = {rid: [] for rid in events}
    finished = {}
    done = False
    for wire in sse_data(response):
        now = clock()
        if wire == "[DONE]":
            done = True
            break
        data = json.loads(wire)
        for update in data if isinstance(data, list) else [data]:
            if update.get("error"):
                raise ValueError("SGLang SSE error")
            meta = update["meta_info"]
            rid = meta["id"]
            total = meta["completion_tokens"]
            need(
                rid in events
                and type(total) is int
                and counts[rid] <= total <= OUTPUT
                and meta["prompt_tokens"] == lengths[rid],
                "invalid streamed request or token count",
            )
            ids = update["output_ids"]
            need(isinstance(ids, list), "missing HTTP token IDs")
            if len(ids) == total:
                tokens[rid] = ids
            else:
                need(len(ids) == total - counts[rid], "inconsistent incremental token IDs")
                tokens[rid].extend(ids)
            if total > counts[rid]:
                need(rid not in finished, "output after request finished")
                # SGLang's cumulative count includes P's boundary; vLLM starts at fresh D #1.
                if total > 1:
                    events[rid].append((total - 1, now))
                counts[rid] = total
            if meta.get("finish_reason") is not None:
                reason = meta["finish_reason"]
                need(
                    (reason.get("type") if isinstance(reason, dict) else reason)
                    == "length"
                    and total == OUTPUT,
                    "stream did not finish fixed D budget",
                )
                finished[rid] = dict(update, output_ids=tokens[rid])
    need(done and finished.keys() == events.keys(), "incomplete SSE wave")
    return [finished[e["rid"]] for e in entries], events, summarize(events, warm, steps)


def check_client_outputs(results, entries, outputs):
    need(len(results) == len(entries) == len(outputs), "incomplete HTTP outputs")
    for response, entry, proof in zip(results, entries, outputs):
        meta = response["meta_info"]
        reason = meta.get("finish_reason")
        ids = response["output_ids"]
        need((reason.get("type") if isinstance(reason, dict) else reason) == "length"
             and meta["id"] == entry["rid"] == proof["rid"]
             and isinstance(ids, list) and len(ids) == OUTPUT
             and all(type(token) is int and token >= 0 for token in ids)
             and ids[0] == entry["first"]
             and digest(json.dumps(ids[1:], separators=(",", ":")).encode()) == proof["sha256"],
             "client output differs from native completion")


def same_projection_request(left, right):
    return (
        left.get("requested_projection_backend", "bf16") == right.get("requested_projection_backend", "bf16")
        and left.get("marlin_extension_sha256") == right.get("marlin_extension_sha256")
    )


def publish_summary(base, a, out, summary, results):
    summary["reference_arm"] = None
    summary["independent_native_reference_verified"] = False
    summary["output_consistency"] = {"status": "no_reference"}
    if a.reference:
        ref = json.loads((a.reference / "complete.json").read_bytes())
        expected = ref["outputs"]
        observed = summary["outputs"]
        tp_matches = ref.get("tp_size", 8) == summary.get("tp_size", 8)
        identity_matches = ref["identity"] == summary["identity"] and tp_matches
        projection_matches = same_projection_request(ref, summary)
        proof_metadata_matches = len(expected) == len(observed) and all(
            {k: v for k, v in left.items() if k != "sha256"}
            == {k: v for k, v in right.items() if k != "sha256"}
            for left, right in zip(expected, observed)
        )
        outputs_match = expected == observed
        check = {
            "tp_size_matches": tp_matches,
            "identity_matches": identity_matches,
            "requested_projection_matches": projection_matches,
            "proof_metadata_matches": proof_metadata_matches,
            "outputs_match": outputs_match,
            "matching_requests": sum(left == right for left, right in zip(expected, observed)),
            "reference_requests": len(expected),
            "observed_requests": len(observed),
            "reference_arm": ref["arm"],
        }
        reference_wave_matches = (
            identity_matches
            and projection_matches
            and (ref["arm"] == "ref" or ref["steps"] == a.steps)
            and proof_metadata_matches
        )
        summary["reference_arm"] = ref["arm"]
        if not reference_wave_matches:
            summary["output_consistency"] = {"status": "reference_wave_mismatch", **check}
            base.save(out / "reference-check.json", check)
            base.save(out / "diagnostic-summary.json", summary)
            raise ValueError("reference wave or output proof metadata differs")
        need(
            all(len(bytes.fromhex(proof["sha256"])) == 32 for proof in expected),
            "invalid reference suffix digest",
        )
        summary["independent_native_reference_verified"] = outputs_match and (
            ref.get("reference_kind") == f"ordinary_tp{summary.get('tp_size', 8)}_prompt_generation"
            or ref.get("independent_native_reference_verified") is True
        )
        raw_path = a.reference / "private-client-outputs.json"
        if not outputs_match and raw_path.is_file():
            raw = json.loads(raw_path.read_bytes())
            reference_ids = {
                (row["rid"] if "rid" in row else row["meta_info"]["id"]): row["output_ids"]
                for row in raw
            }
            first_differences = {}
            for proof, result in zip(expected, results, strict=True):
                ids = reference_ids.get(proof["rid"], [])
                if (
                    len(ids) != proof["count"]
                    or ids[0] != proof["first"]
                    or digest(json.dumps(ids[1:], separators=(",", ":")).encode())
                    != proof["sha256"]
                ):
                    continue
                first = next(
                    (i for i, (left, right) in enumerate(zip(ids, result["output_ids"]))
                     if left != right),
                    None,
                )
                if first is not None:
                    first_differences[proof["rid"]] = first
            check["first_differing_output_index"] = first_differences
        summary["output_consistency"] = {
            "status": "matching" if outputs_match else "suffix_mismatch",
            **check,
        }
        base.save(out / "reference-check.json", check)
        base.save(out / "diagnostic-summary.json", summary)
        if not outputs_match:
            need(getattr(a, "allow_output_differences", False), "reference greedy output differs")
            base.save(out / "performance-complete.json", summary)
            return
    base.save(out / "complete.json", summary)


def host_snapshot(proc=Path("/proc"), cgroup_mount=Path("/sys/fs/cgroup")):
    # Record shared node and container headroom independently of KV payload bytes.
    info = {}
    for line in (proc / "meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            info[key + "_bytes"] = int(value.split()[0]) * 1024
    cgroup = next(
        (
            line[3:]
            for line in (proc / "self/cgroup").read_text().splitlines()
            if line.startswith("0::")
        ),
        None,
    )
    if cgroup is not None:
        full = cgroup_mount / cgroup.lstrip("/")
        local = full if (full / "memory.current").is_file() else cgroup_mount
        limits = []
        for ancestor in [local, *local.parents]:
            if not ancestor.is_relative_to(cgroup_mount):
                break
            limit, current = ancestor / "memory.max", ancestor / "memory.current"
            if limit.is_file() and current.is_file():
                value = limit.read_text().strip()
                charged = int(current.read_text())
                limits.append(
                    {
                        "path": str(ancestor),
                        "limit_bytes": None if value == "max" else int(value),
                        "current_bytes": charged,
                    }
                )
        info["visible_cgroup_v2"] = limits
    return info


def run(a, runner, *, prepare_only=False):
    base = runner.base
    tp = tensor_parallel_size(a)
    warm = getattr(a, "warm_steps", WARM)
    validate_window(warm, a.steps)
    capture_prefill_chunk(a)
    projection = projection_request(getattr(a, "sm80_marlin_projections", None))
    if a.execute and a.arm != "ref" and a.reference is not None:
        reference = json.loads((a.reference / "complete.json").read_bytes())
        need(same_projection_request(reference, projection),
             "reference requested a different SM80 projection backend or extension")
    need(tp == 8 or not (getattr(a, "capture_native_tp8", False)
                         or getattr(a, "restore_native_tp8", False)),
         "TP8 capsules cannot be captured or restored by a TP4 worker")
    need(
        0 < a.mem_fraction < 1,
        "invalid steady window or memory fraction",
    )
    if selection.enabled():
        need(a.arm == "B" and tp == 4 and not a.stream, "native selection requires arm B TP4, no timing stream")
    need(
        bool(a.elastic_config) == (a.arm in ("D", "E")), "D/E require an elastic config"
    )
    pair_hash = None
    if a.config_pair is not None:
        from benchmarks.minimax_policy_pair import validate_launch

        need(a.elastic_config is not None, "config pair applies to the elastic arms")
        pair_hash = validate_launch(
            a.config_pair,
            a.arm,
            a.elastic_config,
            a.wave_json,
            a.mem_fraction,
            a.host_ratio,
            a.host_budget_gib_per_rank,
        )
    if a.elastic_config:
        config = json.loads(a.elastic_config.read_bytes())
        need(
            config["model"] == "minimax_m3"
            and config["mode"] == {"D": "steady", "E": "smooth"}[a.arm],
            "wrong policy",
        )
        frozen.configure(base, a.elastic_config.resolve(strict=True), a.devices)
    frozen.enable_overlap(runner)
    if a.arm in ("A", "ref"):
        frozen.enable_resident(runner)
    need(
        a.host_budget_gib_per_rank is None
        or (
            math.isfinite(a.host_budget_gib_per_rank) and a.host_budget_gib_per_rank > 0
        ),
        "host budget must be finite and positive",
    )
    need(a.arm not in ("A", "ref") or a.host_ratio is None, "resident arm has no host ratio")
    wave = json.loads(a.wave_json.read_bytes())
    selected = wave["rids"]
    need(
        isinstance(selected, list)
        and len(selected) >= 1
        and wave["split"] in ("train", "validation"),
        "invalid wave",
    )
    paths = frozen.select_wave(runner.cohort.manifests, selected)(
        a.capture, len(selected)
    )
    src = a.sglang_python.resolve()
    decode = src / "sglang/srt/disaggregation"
    need(
        base.sha(decode / "decode.py") == base.DECODE
        and not any(
            (decode / x).exists() for x in ("file_handoff.py", "import_wave.py")
        ),
        "wrong installed SGLang",
    )
    sealed = a.sealed / "requests.jsonl"
    sm = json.loads((a.sealed / "manifest.json").read_bytes())
    need(
        base.sha(a.model / "config.json") == base.CONFIG
        and base.sha(sealed) == sm["workload_sha256"]
        and all(base.sha(a.model / k) == v for k, v in sm["tokenizer_files"].items()),
        "wrong model or sealed input",
    )
    manifests = [json.loads(path.read_bytes()) for path in paths]
    aliases = {m["request_alias"] for m in manifests}
    rows = {}
    with sealed.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["request_alias"] in aliases:
                need(row["request_alias"] not in rows, "duplicate sealed alias")
                rows[row["request_alias"]] = row
    entries, inputs = [], []
    for path, m in zip(paths, manifests):
        r = rows[m["request_alias"]]
        ids = r["input_ids"]
        h = base.sha(path)
        need(
            len(ids) == m["prompt_tokens"] > 4096
            and m["model_config_sha256"] == base.CONFIG
            and m["workload_sha256"] == sm["workload_sha256"]
            and m["source_tag"] == r["source_tag"]
            and r["split"] == wave["split"]
            and digest(json.dumps(ids, separators=(",", ":")).encode())
            == m["input_sha256"],
            "producer and sealed request differ",
        )
        entries.append(
            {
                "rid": "b1-import-" + h[:16],
                "sha": h,
                "manifest": str(path.resolve()),
                "length": len(ids),
                "first": m["first_token_id"],
                "source": r["source_tag"],
                "split": r["split"],
                "input_sha": m["input_sha256"],
            }
        )
        inputs.append(ids)
    n = len(entries)
    bounds = runner.cohort.validate(entries, n, None, None)
    a.context = context_length(list(map(len, inputs)), getattr(a, "fixed_context_length", None))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    identity = wave_identity(entries, tp)
    capture_tp8 = getattr(a, "capture_native_tp8", False)
    restore_tp8 = getattr(a, "restore_native_tp8", False)
    need(not capture_tp8 or a.arm == "ref", "TP8 capture requires the native reference")
    need(not restore_tp8 or (a.arm in ("A","B","D","E") and a.reference), "TP8 restore requires a decoder and its paired native reference")
    if a.arm == "ref":
        native_reference(a, base, entries, inputs, identity)
        return
    graph, consumer, overlay, events = (
        out / name for name in ("v5", "consumer", "overlay", "events")
    )
    events.mkdir()
    base.extract(a.release / "minimax-native-pd-waves-v5.tar.gz", base.V5, graph)
    base.extract(
        a.release / "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz",
        base.CONSUMER,
        consumer,
    )
    base.mirror(src, overlay, consumer)
    runner.patch_overlay(overlay)
    if tp == 4:
        from benchmarks.minimax_tp4_receiver import apply_overlay as apply_tp4
        base.save(out / "tp4-receiver-overlay.json", apply_tp4(overlay, resident=a.arm == "A"))
    from benchmarks.minimax_sparse_vmm_safety import apply_overlay
    # Apply the same padding-slot safety fix to A/B/D/E. A private symlink mirror
    # is detached before writing, so neither the pinned installation nor weights change.
    base.save(out / "sparse-kernel-overlay.json", apply_overlay(overlay))
    if restore_tp8 and a.arm != "A":
        from benchmarks.minimax_native_tp8_capsule import patch_hisparse
        patch_hisparse(overlay / "sglang/srt/disaggregation/file_handoff.py")
    spec = out / "wave.json"
    env = base.environment(a, graph, overlay, None, events)
    env["HISPARSE_MINIMAX_PADDING_SAFETY"] = "v1"
    env["MM_STEADY_TP"] = str(tp)
    if tp == 4 and a.arm in ("B", "D", "E"):
        env["HISPARSE_MINIMAX_FILE_HANDOFF"] = "b8-overlap-tp4"
    if restore_tp8 and a.arm in ("D", "E"):
        env["HISPARSE_MINIMAX_FILE_HANDOFF"] = "b8-overlap-tp8"
    for key in ("MM_TP8_NATIVE_RESTORE", "MM_TP8_NATIVE_SHA", "MM_TP8_NATIVE_CAPTURE"):
        env.pop(key, None)
    if restore_tp8:
        from benchmarks.minimax_native_tp8_capsule import checked
        paired = json.loads((a.reference / "complete.json").read_bytes())
        root = a.reference.resolve() / "tp8-capsule"
        sha = paired["tp8_capsule_sha256"]
        manifest = json.loads(checked(root / "manifest.json", sha))
        need(paired["arm"] == "ref" and manifest["identity"] == paired["identity"] == identity
             and len(paired["outputs"]) == len(entries), "different TP8 native reference")
        for e, proof in zip(entries, paired["outputs"], strict=True):
            row = manifest["requests"][e["rid"]]
            need(row["selector_manifest"] == e["sha"] and row["input_sha"] == e["input_sha"]
                 and row["suffix_sha"] == proof["sha256"] and e["rid"] == proof["rid"]
                 and row["first"] == proof["first"], "different paired native continuation")
            e["first"] = row["first"]
        env.update(MM_TP8_NATIVE_RESTORE=str(root), MM_TP8_NATIVE_SHA=sha)
    base.save(spec, entries)
    env.update(
        CUDA_VISIBLE_DEVICES=a.devices,
        MM_WAVE_SPEC=str(spec),
        MM_WAVE_SHA=base.sha(spec),
        MM_WAVE_EVENTS=str(events),
        MM_STEADY_STEPS=str(a.steps),
        MM_STEADY_WARM_STEPS=str(warm),
        MM_STEADY_ARM=a.arm,
    )
    cmd = command(base, a, n)
    base.save(
        out / "plan.json",
        {
            "cmd": cmd,
            "arm": a.arm,
            "tp_size": tp,
            "batch": n,
            "split": wave["split"],
            "bounds": bounds,
            "identity": identity,
            "steps": a.steps,
            "warm": warm,
            "timing_end_boundary": TIMING_END_BOUNDARY,
            "sglang_max_new_tokens": OUTPUT,
            "decode_outputs": DECODE_OUTPUT,
            "config_pair_sha256": pair_hash,
            "stream": a.stream,
            "allow_output_differences": getattr(a, "allow_output_differences", False),
            "host_budget_gib_per_rank": a.host_budget_gib_per_rank,
            "requested_host_ratio": a.host_ratio,
            **projection,
        },
    )
    if prepare_only:
        return dict(cmd=cmd, env=env, out=out, entries=entries, inputs=inputs,
                    overlay=overlay, events=events, identity=identity)
    if not a.execute:
        return
    body = {
        "input_ids": inputs,
        "rid": [e["rid"] for e in entries],
        "bootstrap_host": ["2.2.2.2"] * n,
        "bootstrap_room": list(range(1234567, 1234567 + n)),
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": OUTPUT,
            "ignore_eos": True,
        },
        "return_logprob": False,
        "stream": a.stream,
    }
    base.save(out / "host-before-start.json", host_snapshot())
    with base.service(cmd, env, out / "worker", a.port):
        base.save(out / "host-after-start.json", host_snapshot())
        url = f"http://127.0.0.1:{a.port}"
        with urlopen(url + "/server_info", timeout=30) as response:
            info = json.load(response)
        base.save(out / "server-info.json", info)
        need(info["max_running_requests"] >= n, "insufficient live batch capacity")
        from benchmarks.minimax_wave_capacity import audit as audit_wave_capacity

        capacity = audit_wave_capacity(
            info, entries, a.arm, tp, out / "worker/server.log",
            output_tokens=OUTPUT, page_rows=int(cmd[cmd.index("--page-size") + 1]),
        )
        base.save(out / "wave-capacity.json", capacity)
        need(capacity["status"] != "impossible", capacity["reason"])
        req = Request(
            url + "/generate",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        clocks = GpuClocks(a.devices).start()
        try:
            with urlopen(req, timeout=7200) as response:
                if a.stream:
                    results, client_events, client_metrics = sglang_stream(
                        response, entries, a.steps, warm=warm
                    )
                    base.save(out / "private-client-events.json", client_events)
                else:
                    results = json.load(response)
            if isinstance(results, dict):
                results = [results]
            need(len(results) == n, "wrong HTTP batch")
            for e, result in zip(entries, results):
                meta = result["meta_info"]
                need(
                    (meta["id"], meta["prompt_tokens"], meta["completion_tokens"])
                    == (e["rid"], e["length"], OUTPUT),
                    "wrong response identity or length",
                )
            deadline = time.monotonic() + 90
            while not all(
                (events / f"steady-rank-{i}.json").exists() for i in range(tp)
            ):
                if time.monotonic() > deadline:
                    raise TimeoutError("missing terminal rank receipt")
                time.sleep(0.2)
        finally:
            clocks.stop()
        base.save(out / "host-after-wave.json", host_snapshot())
    summary = collect(events, entries, a.steps, a.arm, sha if restore_tp8 else None, tp_size=tp, warm=warm)
    base.save(out / "private-client-outputs.json", [
        {"rid": r["meta_info"]["id"], "output_ids": r["output_ids"],
         "finish_reason": r["meta_info"].get("finish_reason")} for r in results
    ])
    check_client_outputs(results, entries, summary["outputs"])
    summary["client_outputs_verified"] = True
    if selection.enabled():
        base.save(out / "native-selection-summary.json", dict(
            arm="B", tp_size=tp, batch=n, fixed_decode_outputs=DECODE_OUTPUT,
            native_overlap=True, full_graph_steps=[json.loads(
                (events / f"steady-rank-{rank}.json").read_bytes())["returned_graphs"] for rank in range(tp)],
            timing_qualified=False, client_outputs_verified=True,
            rows=selection.analyze(events, entries),
        ))
        return
    # Preserve sampled clocks even if qualification fails after a successful run.
    base.save(out / "gpu-clock-samples.json", {
        "columns": ["monotonic_ns", "index", "uuid", "sm_mhz", "memory_mhz"],
        "samples": clocks.samples, "error": clocks.error,
    })
    summary["gpu_clocks"] = clocks.summarize(
        *summary["common_host_window_ns"], a.expect_sm_mhz
    )
    need(
        set(summary["rank_gpu_uuids"])
        == {
            b["uuid"].lower().removeprefix("gpu-")
            for b in summary["gpu_clocks"].values()
        },
        "sampled GPU UUIDs differ from the actual TP rank devices",
    )
    if a.stream:
        summary["client_cadence"] = client_metrics
    if a.host_budget_gib_per_rank is not None:
        budget = int(a.host_budget_gib_per_rank * (1 << 30))
        sizes = [r["host_main_bytes"] for r in summary["capacity_at_release"]]
        summary["host_budget"] = {
            "bytes_per_rank": budget,
            "unused_bytes_per_rank": [budget - v for v in sizes],
        }
        base.save(out / "host-budget.json", summary["host_budget"])
        need(
            all(v <= budget for v in sizes),
            "measured host KV exceeds shared budget; inspect host-budget.json",
        )
    summary["config_pair_sha256"] = pair_hash
    summary["identity"] = identity
    if os.environ.get("MM_SGL_MISS_AUDIT") == "1":
        summary.update(timing_qualified=False, diagnostic_kind="in-graph-pre-swap-state",
                       diagnostic_note="Graph snapshot copies and sampled synchronous CPU reads; not clean performance")
    summary.update(projection)
    if restore_tp8:
        summary["tp8_capsule_sha256"] = sha
    publish_summary(base, a, out, summary, results)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "release",
        "capture",
        "model",
        "sealed",
        "sglang-python",
        "out",
        "wave-json",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=[*list("ABDE"), "ref"], required=True)
    p.add_argument(
        "--host-ratio",
        type=int,
        help="explicit calibrated HiSparse host/device row ratio",
    )
    p.add_argument(
        "--host-budget-gib-per-rank",
        type=float,
        help="audit measured host main-KV bytes against a common budget",
    )
    p.add_argument(
        "--stream",
        action="store_true",
        help="collect real client token arrivals and coalescing",
    )
    p.add_argument(
        "--config-pair",
        type=Path,
        help="verify the frozen D/E policy, wave and resource contract",
    )
    p.add_argument("--elastic-config", type=Path)
    p.add_argument(MARLIN_FLAG, type=Path, metavar="PATH",
                   help="request the pinned SM80 Marlin projection backend")
    p.add_argument("--reference", type=Path)
    p.add_argument(
        "--allow-output-differences",
        action="store_true",
        help="publish performance-only results when the reference generation suffix differs",
    )
    p.add_argument("--capture-native-tp8", action="store_true")
    p.add_argument("--capture-prefill-chunk", type=int, metavar="TOKENS",
                   help="override the native TP8 P capture chunk (positive multiple of 128)")
    p.add_argument("--restore-native-tp8", action="store_true")
    p.add_argument("--devices", required=True, help="explicit authorized four or eight GPU device IDs")
    p.add_argument(
        "--expect-sm-mhz",
        type=int,
        help="require every sampled steady SM clock to match",
    )
    p.add_argument("--port", type=int, default=31118)
    p.add_argument("--mem-fraction", type=float, default=0.94)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--warm-steps", type=int, default=WARM,
                   help="real decode steps before timing; warm+steps must leave one real lookahead step")
    p.add_argument("--fixed-context-length", type=int,
                   help="freeze per-request context capacity across a batch search; never a total-token cap")
    p.add_argument("--execute", action="store_true")
    return p


@contextmanager
def load_runner(release):
    archive = release / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz"
    need(digest(archive.read_bytes()) == frozen.GRAPH_BUNDLE_SHA, "wrong release")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(archive) as t:
            t.extractall(tmp, filter="data")
        frozen.repair_wave(Path(tmp) / "import_wave.py")
        sys.path.insert(0, tmp)
        spec = importlib.util.spec_from_file_location(
            "minimax_release", Path(tmp) / "run.py"
        )
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        try:
            yield runner
        finally:
            sys.path.remove(tmp)


def main():
    a = parser().parse_args()
    os.umask(0o077)
    with load_runner(a.release) as runner:
        run(a, runner)


if __name__ == "__main__":
    main()
