"""Real-machine entry for GLM-5.3 dynamic per-layer tiers on A100 TP8.

    preflight  identity, sealed-P readiness, CPU and install regression (writes preflight.json)
    plan       controlled closed-loop transitions and the expected state sequence
    argv       derive the dynamic arm's receiver argv from the operator-verified base argv
    env        environment for the dynamic arm's receiver launch
    verify     closed-loop verdict from one run directory's receipts (writes closed-loop.json)
    summarize  public aggregate over verified runs, with pass / fail / not run per item

The receiver itself is ``benchmarks.vllm_hma_wave launch|run`` with the argv and
environment produced here; see docs/implementation/glm53-dynamic-offload.md.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime import vllm_glm_dynamic_manifest as dm

SUMMARY_SCHEMA = "glm53-dynamic-run-summary-v1"
VERDICT_SCHEMA = "glm53-dynamic-closed-loop-v1"
EXPECTED_IMAGE = "sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1"
INDEXER_VARIANT = "torch-exact-score-id-v1"
# Follower neighbours first, then across S57 into owner tiers, S78, and back down.
CLOSED_LOOP_TIERS = (1, 2, 1, 0, 2, 5, 6, 9, 8, 7)
CPU_TESTS = ("runtime.test_vllm_glm_dynamic_manifest", "runtime.test_vllm_glm_dynamic_layout",
             "runtime.test_vllm_glm_dynamic_coordinator", "runtime.test_vllm_glm_dynamic_runtime",
             "runtime.test_vllm_glm_layer", "benchmarks.test_vllm_glm_dynamic_run")
REPO = Path(__file__).resolve().parents[1]
STATUSES = ("pass", "fail", "not_run")


def item(name, status, **detail):
    if status not in STATUSES:
        raise ValueError(status)
    return dict(name=name, status=status, **detail)


def pins():
    """Every module file the dynamic overlay loads, with the SHA it requires."""
    from benchmarks import vllm_minimax_host as host
    from runtime import vllm_glm_dynamic_engine as engine
    from runtime import vllm_glm_dynamic_overlay as overlay
    from runtime import vllm_glm_layer_overlay as static
    result = {name: host.PINS[name] for name in overlay.HOST}
    result.update({name: static.PINS[name] for name in overlay.ATTENTION})
    result.update(overlay.DELEGATED)
    result[overlay.ENGINE] = engine.PIN
    return result


def source_identity(vllm_root):
    """``vllm_root`` is the installed ``vllm`` package directory."""
    mismatched = {}
    for name, expected in pins().items():
        path = Path(vllm_root, *name.split(".")[1:]).with_suffix(".py")
        actual = sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if actual != expected:
            mismatched[name] = dict(expected=expected, actual=actual)
    return item("vllm_sources", "fail" if mismatched else "pass", modules=len(pins()), mismatched=mismatched)


def weights(model, index, *, metadata_only):
    raw = Path(index).read_bytes()
    shards = sorted(set(json.loads(raw)["weight_map"].values()))
    absent = [s for s in shards if not (Path(model) / s).is_file()]
    status = "pass" if metadata_only or not absent else "fail"
    return item("weights", status, index_sha256=sha256(raw).hexdigest(), shards=len(shards),
                absent=len(absent), metadata_only=metadata_only)


def sealed_p(cohort_path, *, tp, weights_sha256):
    problems, entries = [], json.loads(Path(cohort_path).read_bytes())
    for index, entry in enumerate(entries):
        root = Path(entry["capture"])
        try:
            job = json.loads((root / "job.json").read_bytes())
            done = json.loads((root / "complete.json").read_bytes())
            json.loads(Path(entry["reference"]).read_bytes())
            if job.get("tp") != tp or done.get("tp") != tp:
                problems.append(f"entry {index}: captured at TP{job.get('tp')}, not TP{tp}")
            if weights_sha256 is not None and job.get("checkpoint_sha256") != weights_sha256:
                problems.append(f"entry {index}: sealed with a different checkpoint")
            missing = [r for r in range(tp) if not (root / f"rank-{r}" / "receipt.json").is_file()]
            if missing:
                problems.append(f"entry {index}: no rank receipts for {missing}")
        except (OSError, KeyError, ValueError) as error:
            problems.append(f"entry {index}: {type(error).__name__}: {error}")
    return item("sealed_p", "fail" if problems or not entries else "pass", requests=len(entries),
                problems=problems)


def run_cpu_tests():
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", *CPU_TESTS], cwd=REPO,
                            capture_output=True, text=True)
    tail = (result.stdout + result.stderr).strip().splitlines()[-3:]
    return item("cpu_tests", "pass" if result.returncode == 0 else "fail", modules=list(CPU_TESTS), tail=tail)


def run_install_check(env):
    """Import every pinned module through the overlay in a fresh interpreter (container load check)."""
    if importlib.util.find_spec("vllm") is None:
        return item("install", "not_run", reason="vllm is not importable here")
    from runtime import vllm_glm_dynamic_overlay as overlay
    code = ("import importlib, json\nfrom runtime.vllm_glm_dynamic_overlay import install, MODULES\n"
            "install()\nprint(json.dumps([importlib.import_module(m).__name__ for m in MODULES]))\n")
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
    loaded = result.stdout.strip().splitlines()[-1:] if result.returncode == 0 else []
    return item("install", "pass" if result.returncode == 0 else "fail", modules=len(overlay.MODULES),
                loaded=json.loads(loaded[0]) if loaded else [], tail=result.stderr.strip().splitlines()[-5:])


def launch_env(manifest_path, receipts, *, force_plan=None, base=None):
    manifest = dm.parse(Path(manifest_path).read_bytes())
    switches = manifest.switches
    env = dict(base if base is not None else os.environ)
    env.update({dm.ENV: str(Path(manifest_path).resolve()), dm.SHA_ENV: manifest.file_sha256,
                dm.RECEIPTS_ENV: str(Path(receipts).resolve()), "VLLM_USE_V2_MODEL_RUNNER": "1"})
    for key, on in (("VLLM_HMA_VERIFIED_RESIDENT_BACKING", switches["verified_resident_backing"]),
                    ("VLLM_HMA_PUBLISH_BACKING_AT_DECODE_BOUNDARY", switches["decode_boundary_publication"])):
        if on:
            env[key] = "1"
        else:
            env.pop(key, None)
    if force_plan is not None:
        env[dm.PLAN_ENV] = str(Path(force_plan).resolve())
        env[dm.PLAN_SHA_ENV] = sha256(Path(force_plan).read_bytes()).hexdigest()
    else:
        env.pop(dm.PLAN_ENV, None)
        env.pop(dm.PLAN_SHA_ENV, None)
    for key in ("VLLM_GLM_LAYER_CONFIG", "VLLM_DYNAMIC_LAYER_CONFIG", "VLLM_PER_LAYER_CONFIG", "VLLM_GLM_SIDESTREAM"):
        env.pop(key, None)
    paths = [str(REPO / "benchmarks" / "vllm_pd_probe"), str(REPO), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    return env


def dynamic_argv(base, manifest):
    """Receiver argv for the dynamic arm: async on, frozen KV budget, no eager or prefix reuse."""
    from benchmarks.pressure_service import pop_option, set_option
    argv = list(base)
    banned = {"--enforce-eager", "--enable-prefix-caching", "--speculative-config", "--no-async-scheduling"}
    found = sorted({arg.split("=")[0] for arg in argv} & banned)
    if found:
        raise ValueError(f"the dynamic arm cannot run with {found}")
    planning = manifest.data.get("planning")
    if planning is None:
        raise ValueError("build the manifest with planning inputs to freeze the KV budget")
    budget = str(planning["gpu_kv_bytes_per_rank"])
    current = pop_option(argv, {"--kv-cache-memory-bytes"})
    if current not in (None, budget):
        raise ValueError(f"base argv KV budget {current} differs from the manifest {budget}")
    set_option(argv, ["--kv-cache-memory-bytes"], budget)
    set_option(argv, ["--block-size"], str(dm.PAGE_TOKENS))
    set_option(argv, ["--tensor-parallel-size", "--tp-size"], str(manifest.tp_size))
    dtype = pop_option(argv, {"--kv-cache-dtype"})
    if dtype not in (None, "auto", "bfloat16"):
        raise ValueError("GLM dynamic tiers need BF16 MLA KV")
    set_option(argv, ["--kv-cache-dtype"], "bfloat16")
    if "--async-scheduling" not in argv:
        argv.append("--async-scheduling")
    buffer = manifest.data["geometry"]["device_buffer_size"]
    if not any(f'"device_buffer_size": {buffer}' in arg or f'"device_buffer_size":{buffer}' in arg for arg in argv):
        raise ValueError(f"base argv must configure HiSparse device_buffer_size {buffer}")
    return argv


def fixed_placement(manifest, tier):
    """VLLM_GLM_LAYER_CONFIG manifest that freezes one tier's mask in the fixed port."""
    from runtime.vllm_glm_layer_policy import Placement
    mask = sorted(manifest.offloaded(tier))
    data = dict(version=1, family="glm53", layer_count=dm.LAYERS, offload_layers=mask)
    Placement.parse(data)
    return data


def switch_activity(manifest, scheduler, captures):
    """Which enabled switches left evidence in this run. Unexercised is not a failure."""
    switches = manifest.switches
    names = {row.get("event") for row in scheduler}
    commits = [row for row in scheduler if row.get("event") == "glm_dynamic_transition"]
    routes = [counts for rows in captures.values() for row in rows[-1:] for counts in row["routes"].values()]
    evidence = dict(
        per_tier_graphs=bool(routes) and all(len(rows[-1]["routes"]) == len(manifest.tiers)
                                             for rows in captures.values() if rows),
        cross_layer_prefetch=any(counts.get("prefetched") for counts in routes),
        sealed_decode_page_fence="glm_dynamic_decode_page_fence" in names,
        sealed_decode_prewarm_requests="glm_dynamic_sealed_decode_prewarm" in names,
        sealed_decode_backup_pages="glm_dynamic_sealed_decode_backup" in names,
        active_reclaim_inflight_native=any(row.get("inflight_native_reclaim", {}).get("calls") for row in commits),
        exact_sealed_hot_demand=any(row.get("sealed_wave_ready") for row in commits),
        verified_resident_backing="verified_resident_backing_published" in names,
        decode_boundary_publication="verified_resident_backing_decode_boundary" in names,
    )
    enabled = {key: seen for key, seen in evidence.items() if switches[key]}
    contradicted = sorted(key for key, seen in evidence.items() if seen and not switches[key])
    status = "fail" if contradicted else ("pass" if all(enabled.values()) else "not_run")
    return item("switch_activity", status, observed=sorted(k for k, v in enabled.items() if v),
                unobserved=sorted(k for k, v in enabled.items() if not v), contradicted=contradicted)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_run(root, manifest, *, tp, plan=None):
    """Closed-loop verdict from scheduler and per-rank receipts of one service run."""
    root = Path(root)
    scheduler = read_jsonl(root / "scheduler.jsonl") if (root / "scheduler.jsonl").exists() else []
    ranks = {r: read_jsonl(root / f"worker-rank-{r}.jsonl") if (root / f"worker-rank-{r}.jsonl").exists() else []
             for r in range(tp)}
    checks, first = [], []

    def fail(name, **detail):
        checks.append(item(name, "fail", **detail))
        first.append(dict(check=name, **detail))

    def events(rows, name):
        return [row for row in rows if row.get("event") == name]

    installs = [read_jsonl(path)[0] for path in sorted(root.glob("install-*.jsonl"))]
    if not installs or any(row["manifest_digest"] != manifest.digest for row in installs):
        fail("install", processes=len(installs))
    else:
        checks.append(item("install", "pass", processes=len(installs)))
    layout = events(scheduler, "glm_dynamic_layout")
    live = [row for row in layout if not row["profiling"]]
    if not live:
        fail("layout")
    else:
        checks.append(item("layout", "pass", gpu_blocks=live[-1]["gpu_blocks"], stride=live[-1]["stride_bytes"]))
    runtime = events(scheduler, "glm_dynamic_engine_runtime")
    async_on = bool(runtime) and all(row["async_scheduling"] for row in runtime)
    checks.append(item("async_scheduling", "pass" if async_on else "fail",
                       recorded=[row["async_scheduling"] for row in runtime],
                       note=None if async_on else "async-off points are diagnostic only"))
    captures = {r: events(rows, "glm_dynamic_graph_capture") for r, rows in ranks.items()}
    bad_capture = []
    for r, rows in captures.items():
        if not rows:
            bad_capture.append(dict(rank=r, reason="no capture receipt"))
            continue
        for tier, counts in rows[-1]["routes"].items():
            resident = dm.LAYERS - manifest.tiers[int(tier)]
            if counts.get("direct", 0) != resident or sum(counts.values()) != dm.LAYERS:
                bad_capture.append(dict(rank=r, tier=int(tier), routes=counts))
    if bad_capture:
        fail("graph_capture", problems=bad_capture[:8])
    else:
        checks.append(item("graph_capture", "pass", tiers=len(manifest.tiers)))
    commits = [row for row in events(scheduler, "glm_dynamic_transition") if row["action"] == "commit"]
    aborts = [row for row in events(scheduler, "glm_dynamic_transition") if row["action"] == "abort"]
    route_problems, payload_problems, replay_problems = [], [], []
    for index, commit in enumerate(commits):
        epoch, tier = commit["proposal_epoch"], commit["target_tier"]
        for r, rows in ranks.items():
            if not any(row["epoch"] == epoch and row["tier"] == tier for row in events(rows, "glm_dynamic_route")):
                route_problems.append(dict(rank=r, epoch=epoch, tier=tier))
            if index + 1 < len(commits) and not any(
                    row["epoch"] == epoch and row["tier"] == tier and row["replays"]
                    for row in events(rows, "glm_dynamic_graph_replays")):
                replay_problems.append(dict(rank=r, epoch=epoch, tier=tier))
        up = tier > commit["from_tier"]
        if up and not (commit["reclaimed_blocks"] or commit["hostcopy_pages"]):
            payload_problems.append(dict(epoch=epoch, tier=tier, reason="no GPU page left the device"))
        if not up:
            restores = {r: [row for row in events(rows, "glm_dynamic_restore") if row["ok"]]
                        for r, rows in ranks.items()}
            sizes = {r: rows[-1]["bytes"] if rows else None for r, rows in restores.items()}
            if commit["restore_pages"] and (None in sizes.values() or len(set(sizes.values())) != 1):
                payload_problems.append(dict(epoch=epoch, tier=tier, restore_bytes=sizes))
    for name, problems in (("route_agreement", route_problems), ("graph_replay", replay_problems),
                           ("payload", payload_problems)):
        if problems:
            fail(name, problems=problems[:8])
        else:
            checks.append(item(name, "pass", transitions=len(commits)))
    misses = [dict(rank=r, **{k: row[k] for k in ("epoch", "tier", "num_tokens")})
              for r, rows in ranks.items() for row in events(rows, "glm_dynamic_graph_miss")]
    if misses:
        fail("graph_buckets", misses=misses[:8])
    else:
        checks.append(item("graph_buckets", "pass"))
    natural = {direction: sum(1 for c in commits if c["forced_at_step"] is None
                              and (c["target_tier"] > c["from_tier"]) == (direction == "up"))
               for direction in ("up", "down")}
    if plan is not None:
        forced = {c["forced_at_step"]: c for c in commits if c["forced_at_step"] is not None}
        missing = [step for step in plan["steps"] if step["at_step"] not in forced
                   or forced[step["at_step"]]["target_tier"] != step["tier"]]
        if missing:
            aborted = {a["forced_at_step"]: a["detail"] for a in aborts if a["forced_at_step"] is not None}
            fail("forced_plan", missing=[dict(step, abort=aborted.get(step["at_step"])) for step in missing][:8])
        else:
            checks.append(item("forced_plan", "pass", steps=len(plan["steps"])))
    checks.append(item("natural_pressure", "pass" if natural["up"] and natural["down"] else "not_run", **natural))
    checks.append(switch_activity(manifest, scheduler, captures))
    comparison = root / "reference-check.json"
    if comparison.exists():
        rows = json.loads(comparison.read_bytes())
        divergent = [row for row in rows if not row["exact_match"]]
        if divergent:
            fail("tokens", first_differing_ordinal=min(r["first_differing_ordinal"] for r in divergent),
                 divergent_requests=len(divergent))
        else:
            checks.append(item("tokens", "pass", requests=len(rows)))
    else:
        checks.append(item("tokens", "not_run", reason="no reference-check.json in the run"))
    status = "fail" if any(c["status"] == "fail" for c in checks) else "pass"
    first_failure = None
    if first:
        first_failure = first[0]
    return dict(schema=VERDICT_SCHEMA, manifest_digest=manifest.digest, tp=tp, status=status,
                transitions=[dict(epoch=c["proposal_epoch"], from_tier=c["from_tier"], to_tier=c["target_tier"],
                                  reason=c["reason"], elapsed_ms=c["elapsed_from_proposal_ms"],
                                  scheduler_step=c["scheduler_step"]) for c in commits],
                aborts=[dict(epoch=a["proposal_epoch"], target_tier=a["target_tier"], detail=a["detail"])
                        for a in aborts],
                checks=checks, first_failure=first_failure)


def summarize(runs, manifest):
    """Public aggregate: no request IDs, prompts or tokens."""
    rows, verdicts = [], []
    for path in runs:
        root = Path(path)
        verdict = json.loads((root / "closed-loop.json").read_bytes()) if (root / "closed-loop.json").exists() else None
        result = next((json.loads((root / name).read_bytes()) for name in ("complete.json", "performance-complete.json")
                       if (root / name).exists()), None)
        timing = (result or {}).get("timing", {})
        cadence = timing.get("client_cadence", {})
        rows.append(dict(run=root.name, mode=(result or {}).get("mode"), verdict=verdict and verdict["status"],
                         decode_tokens_s=timing.get("client_decode_tokens_s"),
                         wave_tpot_ms=timing.get("client_wave_tpot_ms"),
                         request_tpot_p50_ms=cadence.get("per_request_tpot_p50_ms"),
                         request_tpot_p95_ms=cadence.get("per_request_tpot_p95_ms"),
                         transitions=len(verdict["transitions"]) if verdict else None))
        if verdict:
            verdicts.append(verdict)

    def status(names):
        found = [c for v in verdicts for c in v["checks"] if c["name"] in names]
        if not found:
            return "not_run"
        return "fail" if any(c["status"] == "fail" for c in found) else (
            "pass" if all(c["status"] == "pass" for c in found) else "not_run")

    clean = [r for r in rows if r["mode"] == "clean" and r["verdict"] == "pass"]
    return dict(schema=SUMMARY_SCHEMA, manifest_digest=manifest.digest, formal=manifest.data["formal"],
                status=dict(real_machine_correctness=status({"tokens", "payload", "route_agreement", "forced_plan"}),
                            graph_replay=status({"graph_capture", "graph_replay", "graph_buckets"}),
                            combined_optimizations=status({"install", "layout", "async_scheduling",
                                                           "switch_activity"}),
                            clean_performance="pass" if clean and manifest.data["formal"] else "not_run"),
                runs=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("preflight")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--force-plan", type=Path)
    p.add_argument("--vllm-root", type=Path, help="installed vllm package directory")
    p.add_argument("--model", type=Path)
    p.add_argument("--weights-manifest", type=Path)
    p.add_argument("--metadata-only", action="store_true")
    p.add_argument("--cohort", type=Path)
    p.add_argument("--image-digest")
    p.add_argument("--indexer-variant", help="operator-declared GLM indexer selection of the kit image")
    p.add_argument("--skip-cpu-tests", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    q = commands.add_parser("plan")
    q.add_argument("--manifest", type=Path, required=True)
    q.add_argument("--tiers", default=",".join(map(str, CLOSED_LOOP_TIERS)))
    q.add_argument("--start-step", type=int, default=64)
    q.add_argument("--interval", type=int, default=64)
    q.add_argument("--out", type=Path, required=True)
    a = commands.add_parser("argv")
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--base", type=Path, required=True, help="operator-verified receiver argv JSON")
    a.add_argument("--out", type=Path, required=True)
    e = commands.add_parser("env")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--receipts", type=Path, required=True)
    e.add_argument("--force-plan", type=Path)
    v = commands.add_parser("verify")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--force-plan", type=Path)
    f = commands.add_parser("fixed-manifest", help="same-S control for the fixed GLM placement port")
    f.add_argument("--manifest", type=Path, required=True)
    f.add_argument("--tier", type=int, required=True)
    f.add_argument("--out", type=Path, required=True)
    s = commands.add_parser("summarize")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    manifest = dm.parse(args.manifest.read_bytes())
    if args.command == "preflight":
        checks = [item("manifest", "pass", digest=manifest.digest, file_sha256=manifest.file_sha256),
                  item("owner_order_measured", "pass" if manifest.data["formal"] else "fail",
                       source=manifest.data["order"]["owners"])]
        if args.force_plan:
            dm.parse_plan(args.force_plan.read_bytes(), manifest)
            checks.append(item("force_plan", "pass"))
        if args.model:
            config = (args.model / "config.json").read_bytes()
            same = dm.topology_from_config(json.loads(config)) == manifest.topology
            recorded = manifest.data["checkpoint"]["config_sha256"]
            checks.append(item("checkpoint_topology", "pass" if same and recorded in (None, sha256(config).hexdigest())
                               else "fail", config_sha256=sha256(config).hexdigest()))
        checks.append(source_identity(args.vllm_root) if args.vllm_root else item("vllm_sources", "not_run"))
        checks.append(item("image", "not_run") if not args.image_digest else
                      item("image", "pass" if args.image_digest == EXPECTED_IMAGE else "fail",
                           expected=EXPECTED_IMAGE, actual=args.image_digest))
        checks.append(item("indexer_variant", "not_run") if not args.indexer_variant else
                      item("indexer_variant", "pass" if args.indexer_variant == INDEXER_VARIANT else "fail",
                           expected=INDEXER_VARIANT, actual=args.indexer_variant))
        weights_sha = None
        if args.model and args.weights_manifest:
            checks.append(weights(args.model, args.weights_manifest, metadata_only=args.metadata_only))
            weights_sha = checks[-1]["index_sha256"]
        checks.append(sealed_p(args.cohort, tp=manifest.tp_size, weights_sha256=weights_sha) if args.cohort
                      else item("sealed_p", "not_run"))
        checks.append(item("cpu_tests", "not_run") if args.skip_cpu_tests else run_cpu_tests())
        env = launch_env(args.manifest, args.out.parent, force_plan=args.force_plan)
        checks.append(run_install_check(env))
        result = dict(schema="glm53-dynamic-preflight-v1", manifest_digest=manifest.digest, checks=checks,
                      status="fail" if any(c["status"] == "fail" for c in checks) else "pass")
        dm.write_new(args.out, result)
        print(json.dumps({c["name"]: c["status"] for c in checks}, sort_keys=True))
        return 1 if result["status"] == "fail" else 0
    if args.command == "plan":
        plan = dm.force_plan(manifest, [int(t) for t in args.tiers.split(",")], start_step=args.start_step,
                             interval=args.interval)
        dm.write_new(args.out, plan)
        print(json.dumps([(s["at_step"], s["S"], s["direction"]) for s in plan["steps"]]))
        return 0
    if args.command == "argv":
        dm.write_new(args.out, dynamic_argv(json.loads(args.base.read_bytes()), manifest))
        return 0
    if args.command == "env":
        env = launch_env(args.manifest, args.receipts, force_plan=args.force_plan, base={})
        print("\n".join(f"export {key}={json.dumps(value)}" for key, value in sorted(env.items())))
        return 0
    if args.command == "fixed-manifest":
        dm.write_new(args.out, fixed_placement(manifest, args.tier))
        return 0
    if args.command == "verify":
        plan = dm.parse_plan(args.force_plan.read_bytes(), manifest) if args.force_plan else None
        verdict = verify_run(args.run, manifest, tp=manifest.tp_size, plan=plan)
        dm.write_new(args.run / "closed-loop.json", verdict)
        print(json.dumps({c["name"]: c["status"] for c in verdict["checks"]}, sort_keys=True))
        return 1 if verdict["status"] == "fail" else 0
    summary = summarize(args.runs, manifest)
    dm.write_new(args.out, summary)
    print(json.dumps(summary["status"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
