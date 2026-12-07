"""Real open-loop arrivals to an independently qualified TP8 virtual-PD decoder."""

import json
import os
from pathlib import Path
import time
from urllib.request import urlopen

from benchmarks import minimax_pd_steady as steady
from benchmarks.minimax_arrival_manifest import build_plan
from benchmarks.minimax_arrival_worker import prepare_overlay, VARIANT
from benchmarks.minimax_arrival_client import DEFAULT_HTTP_WORKERS, run as offer, telemetry, validate_http_workers
from benchmarks.minimax_arrival_steady import summarize, NS
from benchmarks.minimax_arrival_pressure import summarize_pressure
from benchmarks.minimax_arrival_control_evidence import (
    CONTROL_KEYS as PRESSURE_REFERENCE_KEYS, control_identity, cpu_main_copy_run_limit, async_cpu_main_enabled,
    arrival_http_workers,
)
from benchmarks.minimax_arrival_history_evidence import (
    REPLAY_STOP, WARMUP_ONLY, validate as validate_history, verify_warmup_replay,
)


BUCKETS = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]
DISPATCH_FD_RESERVE = 128
TP8_SERVICE_TASK_RESERVE = 256


def write(path, value):
    raw = json.dumps(value, indent=2).encode()
    with Path(path).open("xb") as handle:
        handle.write(raw)
    return dict(path=str(path), sha256=steady.digest(raw))


def arrival_command(cmd, buckets, max_active):
    cmd = list(cmd)
    if (buckets != sorted(set(buckets)) or not buckets or buckets[0] != 1
            or buckets[-1] != max_active or max_active != 64):
        raise ValueError("this experiment requires the declared variable-B buckets through B64")
    if "--max-total-tokens" in cmd or "--disable-overlap-schedule" in cmd:
        raise ValueError("arrival must retain automatic capacity and native overlap")
    for key, value in {
        "--max-running-requests": str(max_active),
        "--cuda-graph-config": json.dumps(dict(decode=dict(backend="full", bs=buckets),
                                              prefill=dict(backend="disabled"))),
    }.items():
        if cmd.count(key) != 1:
            raise ValueError(f"unexpected native command argument: {key}")
        cmd[cmd.index(key) + 1] = value
    return cmd


def qualified(events):
    return all(any(row.get("event") == "qualified" and row.get("sources") == 16
                   for row in telemetry(events / f"arrival-rank-{rank}.jsonl"))
               for rank in range(8))


def drained(events, *, not_before_ns=0):
    rows = [row for row in telemetry(events / "arrival-rank-0.jsonl")
            if row.get("event") == "sample"]
    if not rows:
        return False
    row = rows[-1]
    return (row["time_ns"] >= not_before_ns
            and time.perf_counter_ns() - row["time_ns"] < 2 * NS
            and row["active"] == row["server_queued"] == 0)


def point_drain(events, trace, plan):
    """Wait only for scheduler telemetry after the client has finished."""
    skipped = trace["precheck_skipped"]
    sent = [row for row in trace["requests"] if row["sent_ns"] is not None]
    expected = len(sent) if skipped else len(plan["arrivals"])
    successes = sum(row["successful"] for row in sent)
    client_complete = trace["drained"] and len(sent) == successes == expected
    not_before_ns = max((row["completed_ns"] for row in sent if row["successful"]), default=0)
    sample_after_ns = max(not_before_ns, trace["effective_offer_end_ns"]) if skipped else not_before_ns
    start = time.monotonic()
    server_empty = False
    if client_complete:
        deadline = start + 3
        while True:
            if drained(events, not_before_ns=sample_after_ns):
                server_empty = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.1, remaining))
    return dict(complete=client_complete and server_empty, client_complete=client_complete,
                server_empty=server_empty, expected_requests=expected, successful_requests=successes,
                last_completion_ns=not_before_ns, closeout_seconds=time.monotonic() - start)


def graph_proof(events, start_ns=0):
    proofs = []
    for rank in range(8):
        hist = {}
        for event in telemetry(events / f"arrival-rank-{rank}.jsonl"):
            if event.get("event") == "decode_histogram" and event["time_ns"] >= start_ns:
                for actual, bucket, full, disabled, count in event["rows"]:
                    if (type(actual) is not int or not 1 <= actual <= BUCKETS[-1]
                            or type(full) is not bool or type(disabled) is not bool
                            or type(count) is not int or count <= 0
                            or (full and (type(bucket) is not int or bucket not in BUCKETS or bucket < actual))
                            or (not full and bucket is not None)):
                        raise ValueError("invalid actual batch/Graph observation")
                    key = (actual, bucket, full, disabled)
                    hist[key] = hist.get(key, 0) + count
        proofs.append(dict(rank=rank, rows=[[*key, count] for key, count in hist.items()],
                           actual_batches=sorted({key[0] for key in hist}),
                           full_graph=bool(hist) and all(key[2] for key in hist),
                           native_overlap=bool(hist) and not any(key[3] for key in hist)))
    return proofs


def graph_qualified(proof, *, variable=False):
    if ([p["rank"] for p in proof] != list(range(8))
            or not all(p["full_graph"] and p["native_overlap"] for p in proof)):
        return False
    batches = proof[0]["actual_batches"]
    if not all(p["actual_batches"] == batches for p in proof):
        return False
    if variable:
        # Qualification is wholly drained, so rank counts and buckets must agree.
        rows = {tuple(row) for row in proof[0]["rows"]}
        return len(batches) >= 2 and all({tuple(row) for row in p["rows"]} == rows for p in proof)
    return True


def host_preflight(snapshot, bytes_needed):
    limits = [snapshot["MemAvailable_bytes"]]
    limits += [row["limit_bytes"] - row["current_bytes"]
               for row in snapshot["visible_cgroup_v2"] if row["limit_bytes"] is not None]
    if min(limits) < bytes_needed:
        raise RuntimeError("visible host/cgroup headroom is below the declared arrival allocation")


def dispatch_resources(offers, *, proc=Path("/proc"), cgroups=Path("/sys/fs/cgroup")):
    """Count inherited descriptor and process limits without opening offer sockets."""
    available = []
    try:
        import resource
    except ImportError:
        resource = None
    if resource is not None:
        descriptors, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if descriptors != resource.RLIM_INFINITY and (proc / "self/fd").is_dir():
            available.append(dict(constraint="RLIMIT_NOFILE", limit=descriptors,
                                  current=len(list((proc / "self/fd").iterdir())),
                                  required_free=offers + DISPATCH_FD_RESERVE))
        if hasattr(resource, "RLIMIT_NPROC") and (proc / "self/status").is_file():
            tasks, _ = resource.getrlimit(resource.RLIMIT_NPROC)
            uid = os.getuid()
            # Linux exempts UID 0 and these effective capabilities from NPROC.
            status = (proc / "self/status").read_text().splitlines()
            caps = next((int(line.split()[1], 16) for line in status if line.startswith("CapEff:")), 0)
            if tasks != resource.RLIM_INFINITY and uid and not caps & ((1 << 21) | (1 << 24)):
                usage = 0
                for entry in proc.iterdir():
                    if not entry.name.isdecimal():
                        continue
                    try:
                        fields = dict(line.partition(":")[::2] for line in (entry / "status").read_text().splitlines())
                    except (FileNotFoundError, ProcessLookupError, PermissionError):
                        continue
                    if "Uid" in fields and int(fields["Uid"].split()[0]) == uid:
                        usage += int(fields["Threads"])
                available.append(dict(constraint="RLIMIT_NPROC", limit=tasks, current=usage,
                                      required_free=offers + TP8_SERVICE_TASK_RESERVE))
    membership = proc / "self/cgroup"
    if membership.is_file():
        for line in membership.read_text().splitlines():
            hierarchy, controllers, group = line.split(":", 2)
            if hierarchy != "0" and "pids" not in controllers.split(","):
                continue
            mount = cgroups if hierarchy == "0" else cgroups / "pids"
            local = mount / group.lstrip("/")
            if not local.is_dir():
                local = mount
            for ancestor in (local, *local.parents):
                if not ancestor.is_relative_to(mount):
                    break
                ceiling, usage = ancestor / "pids.max", ancestor / "pids.current"
                if ceiling.is_file() and usage.is_file():
                    value = ceiling.read_text().strip()
                    if value != "max":
                        available.append(dict(constraint=str(ceiling), limit=int(value),
                                              current=int(usage.read_text()),
                                              required_free=offers + TP8_SERVICE_TASK_RESERVE))
    return dict(max_planned_offers=offers, fd_reserve=DISPATCH_FD_RESERVE,
                service_task_reserve=TP8_SERVICE_TASK_RESERVE, checked_limits=available)


def dispatch_preflight(snapshot):
    failures = [f"{row['constraint']} has {row['limit'] - row['current']} free; {row['required_free']} required"
                for row in snapshot["checked_limits"] if row["limit"] - row["current"] < row["required_free"]]
    if failures:
        raise RuntimeError("insufficient arrival HTTP dispatch headroom: " + ", ".join(failures))


def pressure_precheck(events, timing):
    """Cheap CPU state evidence only; no fabricated miss or transfer counts."""
    from runtime.elastic_kv import OFFLOADED
    now = timing["current_time_ns"]
    start = max(timing["origin_ns"], now - 10 * NS)
    ranks, states = [], []
    for rank in range(8):
        rows = telemetry(events / f"arrival-rank-{rank}.jsonl")
        modes = [row for row in rows if row.get("event") == "layer_state" and row["time_ns"] <= now]
        layers = [] if not modes else [i for i, mode in enumerate(modes[-1]["layers"]) if mode == OFFLOADED]
        valid = bool(modes) and len(modes[-1]["layers"]) == 60
        ranks.append(dict(rank=rank, complete_state=valid, offloaded_layers=layers))
        states.append(tuple(layers) if valid else None)
    samples = [row for row in telemetry(events / "arrival-rank-0.jsonl")
               if row.get("event") == "sample" and start <= row["time_ns"] <= now]
    covered = (len(samples) >= 20 and samples[0]["time_ns"] <= start + NS
               and samples[-1]["time_ns"] >= now - NS
               and max(b["time_ns"] - a["time_ns"] for a, b in zip(samples, samples[1:])) <= NS)
    active_fraction = (sum(row["active"] > 0 and 0 < row["offloaded_layers"] < 60 for row in samples)
                       / len(samples)) if samples else 0
    eligible = (covered and active_fraction >= 0.9 and states[0] is not None and 0 < len(states[0]) < 60
                and all(state == states[0] for state in states))
    return dict(eligible=eligible, reason="active_offload" if eligible else "no_verified_sustained_offload",
                observation_seconds=(now - start) / NS, samples=len(samples),
                active_offload_fraction=active_fraction, ranks=ranks,
                active_batch_range=[min(row["active"] for row in samples), max(row["active"] for row in samples)]
                if samples else None, miss_rate="not_measured_by_this_cpu_state_precheck")


def pressure_reference(path, receipt):
    return _validate_pressure_reference(json.loads(path.read_bytes()), receipt)


def _validate_pressure_reference(ref, receipt):
    schema = ref.get("schema")
    normalized = ref | {"cpu_main_copy_max_runs": cpu_main_copy_run_limit(ref),
                        "async_cpu_main": async_cpu_main_enabled(ref),
                        "arrival_http_workers": arrival_http_workers(ref)}
    if (schema not in ("minimax-arrival-pressure-evidence-v1", "minimax-arrival-pressure-evidence-v2")
            or ("profiled" in ref and ref["profiled"] is not False)
            or type(ref.get("pin_arrival_staging")) is not bool
            or type(ref.get("pinned_source_bank_bytes_per_rank")) is not int
            or type(ref.get("contiguous_arrival_copy")) is not bool
            or any(normalized.get(key) != value for key, value in control_identity(receipt).items())
            or ref.get("source_series") != "D" or not ref.get("eligible_rates")):
        raise ValueError("controls require matched measured automatic-offload pressure evidence")
    if schema == "minimax-arrival-pressure-evidence-v2":
        point = ref.get("point", {})
        status = point.get("throughput_status")
        if (not all(point.get(key) is True for key in (
                "control_eligible", "measurement_verified", "mechanism_verified",
                "drain_verified", "qualification_verified"))
                or status not in ("steady", "verified_overload")
                or ref["eligible_rates"] != [point.get("target_rps")]
                or (status == "verified_overload" and point.get("steady_tokens_s") is not None)
                or not ref.get("evidence_sha256")):
            raise ValueError("v2 controls require verified independent mechanism, measurement and drain evidence")
    return ref


def pressure_evidence(receipt, accepted, prechecks):
    return dict(schema="minimax-arrival-pressure-evidence-v1", source_series="D",
                eligible_rates=accepted, prechecks=prechecks,
                **control_identity(receipt))


def formal_point(trace, events, *, warmup_ns, window_ns):
    point = summarize(trace, warmup_ns=warmup_ns, window_ns=window_ns)
    pressure = summarize_pressure(
        {rank: telemetry(events / f"arrival-rank-{rank}.jsonl") for rank in range(8)},
        start_ns=trace["measured"]["start_ns"], stop_ns=trace["measured"]["end_ns"],
        throughput_point=point, graph_buckets=BUCKETS,
    )
    if "missing_measured_full_graph_or_overlap_evidence" in pressure["reasons"]:
        point.update(stable=False, steady_tokens_s=None)
        point["reasons"].append("missing_measured_full_graph_or_overlap_evidence")
    if not pressure["stable_layer_state"]:
        point.update(stable=False, steady_tokens_s=None)
        point["reasons"].append("measured_residency_not_stable_or_verified")
    return dict(point, graph_proof=pressure["actual_batch_by_rank"], pressure=pressure)


INDEPENDENT_RESIDENT_SCOPE = "independent_resident_capacity"


def independent_resident_mode(a):
    enabled = getattr(a, "independent_resident_capacity", False)
    reference = bool(a.pressure_reference or getattr(a, "history_reference", None))
    if enabled and (a.arm != "A" or a.series != "A" or reference):
        raise ValueError("independent resident capacity requires A and no D comparison reference")
    if not enabled and (a.series in ("A", "R")) != reference:
        raise ValueError("A/random controls require D pressure evidence; automatic D must establish its own")
    return enabled


def prepare(a, runner):
    run_limit = cpu_main_copy_run_limit(vars(a))
    async_cpu = async_cpu_main_enabled(vars(a))
    workers = validate_http_workers(getattr(a, "arrival_http_workers", DEFAULT_HTTP_WORKERS))
    history_path = getattr(a, "history_reference", None)
    if (a.arm not in ("A", "D") or a.series not in ("A", "D", "R")
            or (a.arm == "A") != (a.series == "A") or steady.tensor_parallel_size(a) != 8
            or not a.restore_native_tp8 or a.reference is None or not a.stream
            or not a.allow_output_differences):
        raise ValueError("arrival requires A/D TP8 native capsule, streaming, and explicit performance-only labeling")
    for key in ("MM_STEADY_RESIDENCY", "MM_TP4_TEACHER_CONFIG", "MM_TEACHER_CONFIG",
                "MM_SGL_NATIVE_SELECTION", "MM_SGL_MISS_AUDIT", "MM_LAYER_PROFILE_CONFIG"):
        if os.environ.get(key) not in (None, "", "0"):
            raise ValueError(f"fixed-wave or diagnostic hook is enabled: {key}")
    budget = os.environ.get("MINIMAX_GPU_KV_BUDGET_BYTES", "")
    if not budget.isascii() or not budget.isdecimal() or int(budget) <= 0:
        raise ValueError("all three arrival arms require one predeclared GPU KV byte budget")
    if a.arm == "D" and (a.host_ratio != 2 or a.config_pair is None):
        raise ValueError("this bounded-staging experiment requires the frozen R2 resource contract")
    if a.arm == "D":
        from benchmarks.minimax_policy_pair import PRESSURE_ONLY
        policy = json.loads(a.config_pair.read_bytes())
        if (policy.get("admission_experiment") != PRESSURE_ONLY
                or policy.get("fixed_level") is not None
                or ("random_residency" in policy) != (a.series == "R")):
            raise ValueError("arrival requires the corresponding automatic pressure-only D or random policy")
    if a.pressure_reference and history_path:
        raise ValueError("choose one control reference mode")
    independent = independent_resident_mode(a)
    if (a.rates != sorted(set(a.rates)) or not a.rates or any(r <= 0 for r in a.rates)
            or a.warmup_seconds < 60 or a.measure_seconds < 120 or a.drain_seconds < 120):
        raise ValueError("invalid predeclared rate grid or observation windows")
    # Reuse all model, sealed-input, capsule, projection and policy checks. This
    # returns before service startup; the original fixed-wave runner is unchanged.
    prepared = steady.run(a, runner, prepare_only=True)
    out, entries = prepared["out"], prepared["entries"]
    env, cmd = dict(prepared["env"]), arrival_command(prepared["cmd"], BUCKETS, 64)
    pins = prepare_overlay(prepared["overlay"] / "sglang/srt/disaggregation")
    capsule_root = Path(env["MM_TP8_NATIVE_RESTORE"])
    capsule_raw = (capsule_root / "manifest.json").read_bytes()
    capsule = json.loads(capsule_raw)
    sources = {entry["rid"]: ids for entry, ids in zip(entries, prepared["inputs"], strict=True)}
    ids_ref = write(out / "private-source-inputs.json", sources)
    # The R2 main host allocation cannot exceed this shared main/index byte cap.
    # This is a preparation bound; the real allocator receipts are kept too.
    host_bound = int(budget) if a.arm == "D" else 0
    common = dict(capsule_sha256=env["MM_TP8_NATIVE_SHA"], source_bank_size=16,
                  host_bytes_per_rank=host_bound, numa_ranks=4,
                  max_inflight=64, graph_buckets=BUCKETS)
    qualification = build_plan(entries, capsule_raw, target_rps=20, warmup_s=0,
                               measured_s="0.8", drain_s=a.drain_seconds,
                               run_id="qualification", **common)
    validate_http_workers(workers, planned_requests=len(qualification["arrivals"]))
    qual_ref = write(out / "private-qualification.json", qualification)
    plans, refs = [], []
    for i, rate in enumerate(a.rates):
        plan = build_plan(entries, capsule_raw, target_rps=rate, warmup_s=a.warmup_seconds,
                          measured_s=a.measure_seconds, drain_s=a.drain_seconds,
                          run_id=f"rate-{i:02d}", **common)
        validate_http_workers(workers, planned_requests=len(plan["arrivals"]))
        refs.append(write(out / f"private-plan-{i:02d}.json", plan))
        plans.append(plan)
    events = out / "arrival-events"
    events.mkdir()
    stage_payload = qualification["resources"]["source_bank_bytes_per_rank"]
    stage_cap = stage_payload + 64 * 1024**2
    cfg = dict(schema="minimax-arrival-worker-v1", plan_paths=refs,
               qualification_plan=qual_ref, wave=dict(path=env["MM_WAVE_SPEC"], sha256=env["MM_WAVE_SHA"]),
               inputs=ids_ref, capsule_root=str(capsule_root), events_dir=str(events),
               max_staging_bytes=stage_cap, pin_staging=a.pin_arrival_staging,
               cpu_contiguous_copy=a.contiguous_arrival_copy,
               cpu_main_copy_max_runs=run_limit,
               async_cpu_main=async_cpu,
               staging_runtime_reserve_bytes_per_rank=4 * 1024**3)
    cfg_ref = write(out / "private-worker-config.json", cfg)
    for key in ("MM_STEADY_STEPS", "MM_STEADY_WARM_STEPS", "MM_STEADY_ARM", "MM_STEADY_RESIDENCY"):
        env.pop(key, None)
    env.update(MM_ARRIVAL_CONFIG=cfg_ref["path"], MM_ARRIVAL_CONFIG_SHA=cfg_ref["sha256"],
               HISPARSE_MINIMAX_FILE_HANDOFF=VARIANT)
    probe = Path(__file__).resolve().parent / "minimax_arrival_probe"
    env["PYTHONPATH"] = str(probe) + os.pathsep + env["PYTHONPATH"]
    receipt = dict(schema="minimax-arrival-preparation-v1", series=a.series, cmd=cmd,
                   qualification=qual_ref, plan_paths=refs, source_bank_size=16,
                   source_bank_sha256=qualification["source_bank_sha256"],
                   capsule_sha256=env["MM_TP8_NATIVE_SHA"], wave_identity=prepared["identity"],
                   fixed_kv_budget_bytes=int(budget), host_ratio=a.host_ratio,
                   staging_payload_bytes_per_rank=stage_payload,
                   pin_arrival_staging=a.pin_arrival_staging,
                   contiguous_arrival_copy=a.contiguous_arrival_copy,
                   cpu_main_copy_max_runs=run_limit,
                   async_cpu_main=async_cpu,
                   pinned_source_bank_bytes_per_rank=stage_payload if a.pin_arrival_staging else 0,
                   staging_runtime_reserve_bytes_per_rank=cfg["staging_runtime_reserve_bytes_per_rank"],
                   stage_cap_bytes_per_rank=stage_cap, estimated_host_pool_upper_bytes_per_rank=host_bound,
                   host_stage_and_pool_bytes_all_ranks=8 * (stage_cap + host_bound),
                   host_stage_and_pool_bytes_per_four_rank_numa=4 * (stage_cap + host_bound),
                   graph_buckets=BUCKETS, max_running_requests=64, receiver_pins=pins,
                   warmup_s=a.warmup_seconds, measured_s=a.measure_seconds, drain_s=a.drain_seconds,
                   rates=a.rates, arrival_http_workers=workers, inputs_repeated_with_fresh_transport_ids=True,
                   numerical_status="performance-only; strict same-prefix accuracy gate unresolved",
                   import_scope="preloaded CPU source bank; admission, host/GPU import and decode included")
    if independent:
        receipt.update(comparison_scope=INDEPENDENT_RESIDENT_SCOPE, selection_contrast=False)
    history = None
    if history_path is not None:
        history = validate_history(history_path, receipt, qualification, plans)
        for ref in history.get("point_references", [history["target_reference"]]):
            if ref["schema"] != "minimax-arrival-pressure-evidence-v2":
                raise ValueError("matched history requires independently verified v2 report evidence")
            _validate_pressure_reference(ref, receipt)
        report_rates = history.get("report_rates", a.rates[-1:])
        receipt.update(history_sha256=history["history_sha256"],
                       history_only_rates=[rate for rate in a.rates if rate not in report_rates])
        if "report_rates" in history:
            receipt["report_rates"] = report_rates
        write(out / "history-reference.json", history)
    write(out / "arrival-plan.json", receipt)
    reference = None if a.pressure_reference is None else pressure_reference(a.pressure_reference, receipt)
    if reference is not None:
        if any(rate not in reference["eligible_rates"] for rate in a.rates):
            raise ValueError("do not launch controls for rates not qualified by automatic offload")
        write(out / "pressure-reference.json", reference)
    return dict(out=out, env=env, cmd=cmd, events=events, qualification=qualification,
                plans=plans, inputs=sources, first={rid: row["first"] for rid, row in capsule["requests"].items()},
                receipt=receipt, history_only_rates=receipt.get("history_only_rates", ()),
                warmup_only_indices={row["index"] for row in history["prefix"] if row.get("kind") == WARMUP_ONLY}
                if history is not None else set())


def run(a, runner):
    state = prepare(a, runner)
    if not a.execute:
        return
    out, events = state["out"], state["events"]
    workers = arrival_http_workers(state["receipt"])
    snapshot = steady.host_snapshot()
    write(out / "arrival-host-before.json", snapshot)
    host_preflight(snapshot, state["receipt"]["host_stage_and_pool_bytes_all_ranks"])
    largest_offer = max(len(plan["arrivals"]) for plan in [state["qualification"], *state["plans"]])
    limits = dispatch_resources(largest_offer)
    write(out / "arrival-dispatch-preflight.json", limits)
    dispatch_preflight(limits)
    # The outer GPU launch gate also checks per-NUMA available memory before
    # starting this process. Keep the in-process snapshot for allocation audits.
    points, history_points = [], []
    accepted, prechecks = [], []
    with runner.base.service(state["cmd"], state["env"], out / "arrival-worker", a.port):
        url = f"http://127.0.0.1:{a.port}"
        with urlopen(url + "/server_info", timeout=30) as response:
            write(out / "arrival-server-info.json", json.load(response))
        independent = state["receipt"].get("comparison_scope") == INDEPENDENT_RESIDENT_SCOPE
        if independent:
            from benchmarks.minimax_tp4_teacher import budget_receipts

            budget = budget_receipts(out / "arrival-worker" / "server.log",
                                     state["receipt"]["fixed_kv_budget_bytes"], tp=8)
            write(out / "arrival-resident-budget.json", budget)
            if budget["status"] != "attested":
                raise RuntimeError("independent A requires eight rank fixed KV budget receipts")
        trace = offer(url, state["qualification"], state["inputs"], state["first"], arm=a.series,
                      events_file=events / "arrival-rank-0.jsonl", out=out / "qualification",
                      workers=len(state["qualification"]["arrivals"]))
        if failure := trace.get("dispatch_failure"):
            write(out / "qualification" / "drain-receipt.json",
                  dict(point_drain(events, trace, state["qualification"]), dispatch_failure=failure))
            raise RuntimeError("arrival HTTP worker start failed during qualification")
        limit = time.monotonic() + 30
        while not (qualified(events) and drained(events)) and time.monotonic() < limit:
            time.sleep(0.2)
        proof = graph_proof(events)
        write(out / "qualification-proof.json", dict(qualified=qualified(events), drained=drained(events),
                                                      graph=proof, successful=trace["successful_requests"]))
        if (not trace["drained"] or trace["successful_requests"] != 16 or not qualified(events)
                or not drained(events) or not graph_qualified(proof, variable=True)):
            raise RuntimeError("arrival transport/Graph qualification failed; measured offers were not started")
        for i, plan in enumerate(state["plans"]):
            point_dir = out / f"point-{i:02d}"
            history_only = plan["target_rps"] in state.get("history_only_rates", ())
            warmup_only = i in state.get("warmup_only_indices", ())
            gate = None
            if a.series == "D":
                gate = lambda timing: pressure_precheck(events, timing)
            elif warmup_only:
                if not history_only:
                    raise RuntimeError("warmup-only replay cannot be the control target")
                gate = lambda timing: dict(eligible=False, reason=REPLAY_STOP)
            trace = offer(url, plan, state["inputs"], state["first"], arm=a.series,
                          events_file=events / "arrival-rank-0.jsonl", out=point_dir,
                          workers=workers, warmup_gate=gate)
            if a.series == "D":
                prechecks.append(dict(target_rps=plan["target_rps"], receipt=trace["precheck_receipt"]))
            drain = point_drain(events, trace, plan)
            if failure := trace.get("dispatch_failure"):
                drain["dispatch_failure"] = failure
            write(point_dir / "drain-receipt.json", drain)
            if failure:
                write(out / "arrival-incomplete.json", dict(points=points, history_points=history_points,
                      stopped_after=i, reason="client_dispatch_worker_start_failed"))
                raise RuntimeError("arrival HTTP worker start failed during the open-loop offer")
            if warmup_only:
                workload = verify_warmup_replay(
                    plan, trace, {rank: telemetry(events / f"arrival-rank-{rank}.jsonl") for rank in range(8)},
                    drain, a.series,
                )
                point = dict(target_rps=plan["target_rps"], history_only=True, **workload)
                write(point_dir / "history-summary.json", point)
                history_points.append(point)
            elif trace["precheck_skipped"]:
                if a.series != "D":
                    raise RuntimeError("unexpected skipped control offer")
                write(point_dir / "skipped-no-mechanism.json", prechecks[-1])
                if not drain["complete"]:
                    raise RuntimeError("skipped pressure precheck did not drain; stop this owned server")
            else:
                point = formal_point(trace, events, warmup_ns=a.warmup_seconds * NS,
                                     window_ns=a.measure_seconds * NS)
                if not drain["complete"]:
                    point.update(stable=False, steady_tokens_s=None)
                    point["reasons"].append("point_drain_not_verified")
                    point["pressure"]["selection_pressure_eligible"] = False
                    point["pressure"].setdefault("reasons", []).append("point_drain_not_verified")
                point.update(source_bank_sha256=state["receipt"]["source_bank_sha256"],
                             numerical_status=state["receipt"]["numerical_status"])
                if independent:
                    point.update(comparison_scope=INDEPENDENT_RESIDENT_SCOPE, selection_contrast=False)
                if history_only:
                    point["history_only"] = True
                    write(point_dir / "history-summary.json", point)
                    history_points.append(point)
                else:
                    write(point_dir / "summary.json", point)
                    points.append(point)
                if not drain["complete"]:
                    write(out / "arrival-incomplete.json", dict(points=points, history_points=history_points,
                          stopped_after=i,
                          reason="unfinished or failed arrivals; no following rate point was contaminated"))
                    raise RuntimeError("arrival failed to drain cleanly; stop this owned server")
                if a.series == "D" and point["pressure"]["selection_pressure_eligible"]:
                    accepted.append(plan["target_rps"])
            if a.series == "D":
                write(point_dir / "arrival-pressure-eligible-prefix.json",
                      pressure_evidence(state["receipt"], accepted, prechecks))
    if a.series == "D":
        write(out / "arrival-pressure-evidence.json", pressure_evidence(state["receipt"], accepted, prechecks))
    write(out / "arrival-complete.json", dict(schema="minimax-arrival-results-v1", points=points,
                                              history_points=history_points, preparation=state["receipt"]))


def main():
    parser = steady.parser()
    parser.add_argument("--series", choices=("A", "D", "R"), required=True)
    parser.add_argument("--rates", type=float, nargs="+", required=True,
                        help="preselected pressure candidates; no automatic low-pressure sweep")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--pressure-reference", type=Path,
                            help="matched D pressure evidence before launching A or random controls")
    references.add_argument("--history-reference", type=Path,
                            help="replay the executed D prefix and report its predeclared eligible rates")
    references.add_argument("--independent-resident-capacity", action="store_true",
                            help="A only: measure a standalone fully resident capacity sweep")
    parser.add_argument("--arrival-http-workers", type=int, default=DEFAULT_HTTP_WORKERS,
                        help="HTTP dispatch capacity, at least the number of requests in the largest rate plan")
    parser.add_argument("--pin-arrival-staging", action="store_true",
                        help="allocate the final preloaded CPU source bank in pinned memory")
    parser.add_argument("--contiguous-arrival-copy", action="store_true",
                        help="use checked contiguous CPU main-KV copies; keep scatter for other row maps")
    parser.add_argument("--cpu-main-copy-max-runs", type=int, default=0,
                        help="opt into ordered CPU main-KV run copies up to this limit (candidate 64)")
    parser.add_argument("--async-cpu-main", action="store_true",
                        help="prepare CPU main KV behind the native transfer readiness gate; default off")
    parser.add_argument("--warmup-seconds", type=int, default=60)
    parser.add_argument("--measure-seconds", type=int, default=120)
    parser.add_argument("--drain-seconds", type=int, default=180)
    args = parser.parse_args()
    os.umask(0o077)
    with steady.load_runner(args.release) as runner:
        run(args, runner)


if __name__ == "__main__":
    main()
