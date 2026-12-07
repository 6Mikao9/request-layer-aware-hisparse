"""Plot verified matched MiniMax A/D/R arrival points from private run directories."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from benchmarks.minimax_arrival_control_evidence import _verify_intake, _verify_plan, control_identity, SCHEMA, FLOW_REASONS
from benchmarks.minimax_arrival_history_evidence import WARMUP_ONLY, validate as validate_history, verify_warmup_replay
from benchmarks.minimax_arrival_client import add_server_evidence
from benchmarks.minimax_arrival_run import INDEPENDENT_RESIDENT_SCOPE, formal_point, graph_qualified
from benchmarks.minimax_arrival_steady import NS, plot, summarize


ARMS = ("A", "D", "R")


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    with path.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def _clean(row):
    if row.get("profiled", False) is not False or "nsight_capture" in row:
        raise ValueError("profiled observations cannot enter a clean curve")


def _ref(root, ref):
    path = Path(ref["path"])
    path = path if path.is_absolute() else root / path
    if _sha(path) != ref["sha256"]:
        raise ValueError("private plan SHA differs from preparation")
    return _read(path)


def _record(root):
    preparation = _read(root / "arrival-plan.json")
    final, incomplete = root / "arrival-complete.json", root / "arrival-incomplete.json"
    if final.is_file() == incomplete.is_file():
        raise ValueError("expected exactly one clean completion or incomplete run record")
    record = _read(final if final.is_file() else incomplete)
    for row in (preparation, record):
        _clean(row)
    if ((root / "arrival-nsight-capture.json").exists()
            or preparation["schema"] != "minimax-arrival-preparation-v1"
            or (final.is_file() and (record["schema"] != "minimax-arrival-results-v1"
                                    or record["preparation"] != preparation))
            or preparation["series"] not in ARMS):
        raise ValueError("expected a clean run and its matching preparation")
    rates = preparation["rates"]
    if rates != sorted(set(rates)) or any(type(x) not in (int, float) or not isfinite(x) or x <= 0 for x in rates):
        raise ValueError("invalid declared rate grid")
    if incomplete.is_file():
        failed = record["stopped_after"]
        if (type(failed) is not int or not 0 <= failed < len(rates)
                or any(row["target_rps"] not in rates[:failed + 1]
                       for row in record["points"] + record["history_points"])):
            raise ValueError("incomplete run does not identify a valid failed rate")
        record = dict(record, failed_rate=rates[failed],
                      points=[row for row in record["points"] if row["target_rps"] in rates[:failed]],
                      history_points=[row for row in record["history_points"] if row["target_rps"] in rates[:failed]])
    return preparation, record


def _policy(root, prep, override=None):
    from benchmarks.minimax_policy_pair import PRESSURE_ONLY, SOURCE_SHA
    from runtime.elastic_config import parse

    if prep["series"] == "A":
        return None
    cmd = prep["cmd"]
    config_path = Path(cmd[cmd.index("--hisparse-elastic-config") + 1])
    config_path = config_path if config_path.is_absolute() else root / config_path
    pair_path = override if override is not None else config_path.with_name("pair.json")
    pair, config = _read(pair_path), _read(config_path)
    frozen = _read(root / "plan.json")
    pair_sha = _sha(pair_path)
    resolved = parse(config).resolve(range(60))
    if (pair_sha != frozen["config_pair_sha256"] or frozen["identity"] != prep["wave_identity"]
            or pair["schema"] != "minimax-controlled-pair-v1" or pair["fixed_level"] is not None
            or pair["training_file_sha256"] != SOURCE_SHA
            or pair["admission_experiment"] != PRESSURE_ONLY or resolved.slo is not None
            or resolved.model != "minimax_m3" or resolved.mode != "steady"
            or resolved.feature("slo_admission") or not resolved.feature("throughput_guard")
            or resolved.controller["initial_level"] != 0 or resolved.controller["min_level"] != 0
            or resolved.max_level != len(resolved.groups) or resolved.memory["precapture_levels"] != "all"
            or pair["configs"]["D"] != {"file_sha256": _sha(config_path), "resolved_sha256": resolved.digest}
            or pair["groups"] != [list(group) for group in resolved.groups]
            or pair["resources"]["host_ratio"] != prep["host_ratio"]
            or ("random_residency" in pair) != (prep["series"] == "R")):
        raise ValueError("run policy differs from its frozen pressure-only config pair")
    shared = dict(config, layers={key: value for key, value in config["layers"].items() if key != "eviction_order"})
    return dict(pair_sha=pair_sha, source_pair_sha=pair.get("random_residency", {}).get("source_pair_sha256"),
                shared_config=shared, resources=pair["resources"])


def _point(root, prep, row):
    _clean(row)
    rate = row["target_rps"]
    if (row["arm"] != prep["series"] or rate not in prep["rates"]
            or row.get("history_only") or rate in prep.get("history_only_rates", ())
            or row["source_bank_sha256"] != prep["source_bank_sha256"]
            or row["throughput_basis"] != "client_observed_decode_token_delivery"):
        raise ValueError("point differs from its formal preparation")
    directory = root / f"point-{prep['rates'].index(rate):02d}"
    if _read(directory / "summary.json") != row:
        raise ValueError("per-point summary differs from completion record")
    drain_path, trace_path = directory / "drain-receipt.json", directory / "private-trace.json"
    drain, trace = _read(drain_path), _read(trace_path)
    _clean(trace)
    if (not all(drain.get(k) is True for k in ("complete", "client_complete", "server_empty"))
            or trace["target_rps"] != rate or trace["arm"] != prep["series"]
            or trace.get("precheck_skipped") is not False
            or trace["drained"] is not True
            or drain["expected_requests"] != trace["planned_requests"]
            or drain["successful_requests"] != sum(req["successful"] for req in trace["requests"])
            or drain["expected_requests"] != drain["successful_requests"]):
        raise ValueError("point is missing its verified drain or matching trace")
    point_plan = _verify_plan(prep, trace, root / "arrival-plan.json")
    measured = summarize(trace, warmup_ns=prep["warmup_s"] * NS, window_ns=prep["measured_s"] * NS)
    if (row["observed_tokens_s"] != measured["observed_tokens_s"]
            or row["server_received_rps"] != measured["server_received_rps"]
            or row.get("arrival_cadence") != measured.get("arrival_cadence")
            or (row["stable"] and not measured["stable"])):
        raise ValueError("completion summary differs from recomputed SSE throughput")
    origin = trace["offer"]["start_ns"]
    start = origin + prep["warmup_s"] * NS
    stop = start + prep["measured_s"] * NS
    if (trace["measured"] != dict(start_ns=start, end_ns=stop) or trace["offer"]["end_ns"] != stop
            or trace["effective_offer_end_ns"] != stop
            or trace["effective_drain_deadline_ns"] != stop + prep["drain_s"] * NS):
        raise ValueError("formal point trace does not cover the exact frozen measurement and drain")
    events = _rank_events(root)
    _intake_and_empty(trace, events[0], before=_next_offer(root, prep, prep["rates"].index(rate)),
                      drain=drain)
    rebuilt = formal_point(trace, root / "arrival-events", warmup_ns=prep["warmup_s"] * NS,
                           window_ns=prep["measured_s"] * NS)
    # Report files serialize integer histogram keys as strings.
    if any(row.get(key) != value for key, value in json.loads(json.dumps(rebuilt)).items()):
        raise ValueError("point summary differs from recomputed formal point")
    pressure = row["pressure"]
    batches = pressure["actual_batch_by_rank"]
    verified = (len(batches) == 8 and all(b.get("graph") is True and b.get("native_overlap") is True
                                         for b in batches))
    values = row["stable"], row["steady_tokens_s"], row["observed_tokens_s"]
    stable, steady, observed = values
    if (type(stable) is not bool or type(observed) not in (int, float) or not isfinite(observed) or observed < 0
            or (stable and (steady != observed or steady <= 0)) or (not stable and steady is not None)):
        raise ValueError("inconsistent steady and observed throughput")
    hashes = dict(preparation=_sha(root / "arrival-plan.json"), point_plan=point_plan,
                  private_trace=_sha(trace_path), drain_receipt=_sha(drain_path))
    return pressure, verified, hashes


def _history(root, prep, complete, rate):
    path = root / "history-reference.json"
    qualification = _ref(root, prep["qualification"])
    plans = [_ref(root, ref) for ref in prep["plan_paths"]]
    history = validate_history(path, prep, qualification, plans)
    declared = history.get("report_rates", prep["rates"][-1:])
    history_only = [value for value in prep["rates"] if value not in declared]
    stopped = complete.get("failed_rate", float("inf"))
    if (prep.get("history_sha256") != history["history_sha256"]
            or prep.get("report_rates") != history.get("report_rates")
            or prep.get("history_only_rates") != history_only
            or [r["target_rps"] for r in complete["history_points"]] != [v for v in history_only if v < stopped]
            or [r["target_rps"] for r in complete["points"]] != [v for v in declared if v < stopped]
            or any(r.get("history_only") is not True for r in complete["history_points"])
            or rate not in declared or rate >= stopped):
        raise ValueError("control did not complete the bound workload history")
    if complete["history_points"]:
        events = {rank: [json.loads(line) for line in (
            root / "arrival-events" / f"arrival-rank-{rank}.jsonl").read_bytes().splitlines()]
                  for rank in range(8)}
        for summary in complete["history_points"]:
            index = prep["rates"].index(summary["target_rps"])
            expected, plan = history["prefix"][index], plans[index]
            point = root / f"point-{expected['index']:02d}"
            trace = _read(point / "private-trace.json")
            drain = _read(point / "drain-receipt.json")
            for record in (trace, summary):
                _clean(record)
            if _read(point / "history-summary.json") != summary:
                raise ValueError("control history summary differs from its run record")
            _verify_plan(prep, trace, root / "arrival-plan.json")
            if expected.get("kind") == WARMUP_ONLY:
                replay = verify_warmup_replay(plan, trace, events, drain, prep["series"])
                if (any(expected.get(key) != value for key, value in replay.items())
                        or any(summary.get(key) != value for key, value in replay.items())):
                    raise ValueError("control replay differs from the matched warmup prefix hash or count")
            else:
                _verify_intake(trace, events[0])
                rows = trace["requests"]
                if ("kind" in summary or trace["arm"] != prep["series"]
                        or trace.get("precheck_skipped") is not False or trace["drained"] is not True
                        or not all(row["successful"] is True and row["sent_ns"] is not None
                                   and row["received_ns"] is not None for row in rows)
                        or not all(drain.get(k) is True for k in ("complete", "client_complete", "server_empty"))
                        or drain["expected_requests"] != drain["successful_requests"]
                        or drain["expected_requests"] != len(rows)):
                    raise ValueError("full history point was not fully offered and drained")
    return history


def _reference_for_rate(history, rate):
    references = history.get("point_references", [history["target_reference"]])
    selected = [ref for ref in references if ref["point"]["target_rps"] == rate]
    if len(selected) != 1:
        raise ValueError("control has no unique predeclared D evidence for this rate")
    return selected[0]


def _verify_source_history(root, prep, history):
    for row in history["prefix"]:
        index = row["index"]
        directory = root / f"point-{index:02d}"
        if (prep["rates"][index] != row["rate"]
                or prep["plan_paths"][index]["sha256"] != row["frozen_plan_sha256"]
                or _sha(directory / "private-trace.json") != row["trace_sha256"]
                or _sha(directory / "drain-receipt.json") != row["drain_sha256"]):
            raise ValueError("control history prefix differs from the supplied automatic run")


def _independent(prep):
    if "comparison_scope" not in prep:
        return False
    if (prep["comparison_scope"] != INDEPENDENT_RESIDENT_SCOPE or prep["series"] != "A"
            or prep.get("selection_contrast") is not False
            or any(key in prep for key in ("history_sha256", "history_only_rates", "report_rates"))):
        raise ValueError("invalid independent resident capacity scope")
    return True


def _resident_budget(root, prep):
    from benchmarks.minimax_tp4_teacher import budget_receipts

    receipt = _read(root / "arrival-resident-budget.json")
    verified = budget_receipts(root / "arrival-worker" / "server.log", prep["fixed_kv_budget_bytes"], tp=8)
    if (receipt != verified or verified["status"] != "attested"
            or (root / "history-reference.json").exists() or (root / "pressure-reference.json").exists()):
        raise ValueError("independent A lacks verified fixed budget or has a paired-control reference")
    return dict(fixed_profile_target_bytes=verified["target_bytes"],
                resolved_token_capacity_per_rank=verified["max_total_num_tokens_per_rank"],
                resolved_max_running_requests_per_rank=verified["max_running_requests_per_rank"])


def _rank_events(root):
    events = {}
    for rank in range(8):
        path = root / "arrival-events" / f"arrival-rank-{rank}.jsonl"
        events[rank] = [json.loads(line) for line in path.read_bytes().splitlines()]
        stamps = [row["time_ns"] for row in events[rank]]
        if (not stamps or stamps != sorted(stamps)
                or any(type(row["rank"]) is not int or row["rank"] != rank for row in events[rank])):
            raise ValueError("invalid or missing rank telemetry")
    return events


def _next_offer(root, prep, index):
    next_path = root / f"point-{index+1:02d}" / "private-trace.json"
    if index + 1 < len(prep["rates"]) and next_path.is_file():
        return _read(next_path)["offer"]["start_ns"]
    return None


def _intake_and_empty(trace, events, *, before, drain=None):
    _verify_intake(trace, events)
    deadline = trace["effective_drain_deadline_ns"]
    stop = trace["effective_offer_end_ns"]
    rows = trace["requests"]
    if (trace.get("server_receive_boundary") != "native_scheduler_received_on_same_host_monotonic_clock"
            or trace.get("dispatch_failure") or trace["drained"] is not True or not rows
            or any(row["successful"] is not True or None in (
                       row["sent_ns"], row["received_ns"], row["completed_ns"])
                   or not row["scheduled_ns"] <= row["sent_ns"] < stop
                   or not row["sent_ns"] <= row["received_ns"] <= row["completed_ns"] <= deadline
                   or "failed_ns" in row or not row["events"] or row["events"][-1][1] != 512
                   for row in rows)):
        raise ValueError("trace lacks complete native intake and fixed-length output")
    end = max(row["completed_ns"] for row in rows)
    if drain is not None and drain["last_completion_ns"] != end:
        raise ValueError("point drain receipt differs from actual final completion")
    if not any(row["event"] == "sample" and max(end, stop) <= row["time_ns"] <= deadline + 4 * NS
               and (before is None or row["time_ns"] < before)
               and row["active"] == row["server_queued"] == 0 for row in events):
        raise ValueError("trace lacks native server-empty telemetry after the point")
    # Validate the client's sampled queue states against the same native log.
    rebuilt = dict(trace, requests=[dict(row, received_ns=None) for row in rows])
    add_server_evidence(rebuilt, events)
    samples = trace["samples"]
    if (not samples or samples != rebuilt["samples"][:len(samples)]):
        raise ValueError("trace queue samples differ from native telemetry")


def _resident_qualification(root, prep):
    proof = _read(root / "qualification-proof.json")
    trace = _read(root / "qualification" / "private-trace.json")
    _clean(trace)
    plan = _ref(root, prep["qualification"])
    events = _rank_events(root)
    before = _next_offer(root, prep, -1)
    origin = trace["offer"]["start_ns"]
    arrivals, requests = plan["arrivals"], trace["requests"]
    if (plan["tp_size"] != 8 or plan["decode_tokens"] != 512 or trace["arm"] != "A"
            or any(plan[key] != prep[key] for key in ("wave_identity", "capsule_sha256", "source_bank_sha256"))
            or len(arrivals) != len(requests) or len(arrivals) != 16
            or len({row["source_rid"] for row in arrivals}) != 16
            or len({row["transport_rid"] for row in arrivals}) != 16 or trace["http_workers"] != 16
            or any((expected["transport_rid"], expected["source_rid"], origin + round(expected["at_s"] * NS))
                   != (row["transport_rid"], row["source_rid"], row["scheduled_ns"])
                   for expected, row in zip(arrivals, requests, strict=True))
            or (proof["qualified"], proof["drained"], proof["successful"]) != (True, True, 16)
            or not graph_qualified(proof["graph"], variable=True)
            or before is None):
        raise ValueError("independent A lacks original 16-source Graph qualification")
    _intake_and_empty(trace, events[0], before=before)
    for rank, expected in enumerate(proof["graph"]):
        rows = events[rank]
        observed = Counter()
        for row in rows:
            if row["event"] == "decode_histogram" and row["time_ns"] < before:
                for actual, bucket, full, disabled, count in row["rows"]:
                    if (type(actual) is not int or type(bucket) is not int or bucket not in prep["graph_buckets"]
                            or not 1 <= actual <= bucket or full is not True or disabled is not False
                            or type(count) is not int or count <= 0):
                        raise ValueError("independent A qualification Graph histogram is invalid")
                    observed[actual, bucket, full, disabled] += count
        expected_hist = Counter({tuple(row[:-1]): row[-1] for row in expected["rows"]})
        if (observed != expected_hist or not any(row["event"] == "qualified" and row["sources"] == 16
                                                 and origin <= row["time_ns"] < before for row in rows)):
            raise ValueError("independent A qualification differs from the eight native rank logs")


def aggregate(dirs, *, rates=(), policies=None):
    records = {arm: [] for arm in ARMS}
    common = None
    scope = None
    resident_budgets = []
    grid = set(rates)
    for root in dirs:
        prep, complete = _record(root)
        independent = _independent(prep)
        if scope is not None and scope != independent:
            raise ValueError("independent A cannot share a chart or report with matched A/D/R runs")
        scope = independent
        if independent:
            resident_budgets.append(_resident_budget(root, prep))
            _resident_qualification(root, prep)
        policy = _policy(root, prep, (policies or {}).get(root))
        # Receiver hashes and model/TP argv are shared across roles. Host pool
        # allocation is intentionally arm-specific.
        cmd = prep["cmd"]
        identity = control_identity(prep) | {
            "receiver_pins": prep["receiver_pins"],
            "model_path": cmd[cmd.index("--model-path") + 1],
            "tp_size": cmd[cmd.index("--tp-size") + 1],
            "max_running_requests": prep["max_running_requests"],
        }
        if identity["tp_size"] != "8" or (common is not None and common != identity):
            raise ValueError("runs do not share the measured control identity")
        common = identity
        records[prep["series"]].append((root, prep, complete, policy))
        grid.update(set(prep["rates"]) - set(prep.get("history_only_rates", ())))

    d_points, points = {}, {}
    for arm in ("D", "A", "R"):
        for root, prep, complete, policy in records[arm]:
            for row in complete["points"]:
                rate = row["target_rps"]
                key = (arm, rate)
                if key in points:
                    raise ValueError("duplicate arm and rate")
                pressure, graph, hashes = _point(root, prep, row)
                masks = pressure["offloaded_layer_lists_by_rank"]
                known_mask = len(masks) == 8 and masks[0] is not None and all(m == masks[0] for m in masks)
                mixed = (known_mask and 0 < len(masks[0]) < 60
                         and (pressure["active_mixed_fraction"] or 0) >= 0.9)
                execution = graph and known_mask and pressure["stable_layer_state"] is True
                if arm == "D":
                    d_points[rate] = (row, hashes, execution and mixed, masks[0] if known_mask else None,
                                      policy, root, prep)
                elif not scope:
                    history = _history(root, prep, complete, rate)
                    ref = _reference_for_rate(history, rate)
                    if rate not in d_points:
                        raise ValueError("control lacks matching D completion and point evidence")
                    d, d_hashes, d_mechanism, d_mask, d_policy, d_root, d_prep = d_points[rate]
                    outcome = ref["point"]
                    if (ref["schema"] != SCHEMA or ref["eligible_rates"] != [rate]
                            or not all(outcome.get(k) is True for k in (
                                "control_eligible", "mechanism_verified", "measurement_verified",
                                "drain_verified", "qualification_verified"))
                            or outcome["throughput_status"] != ("steady" if d["stable"] else "verified_overload")
                            or any(ref["evidence_sha256"].get(k) != v for k, v in d_hashes.items())
                            or not d_mechanism or outcome["steady_tokens_s"] != d["steady_tokens_s"]
                            or outcome["observed_tokens_s"] != d["observed_tokens_s"]):
                        raise ValueError("control history target does not verify the supplied D point")
                    _verify_source_history(d_root, d_prep, history)
                    if arm == "R" and (policy["source_pair_sha"] != d_policy["pair_sha"]
                                       or policy["shared_config"] != d_policy["shared_config"]
                                       or policy["resources"] != d_policy["resources"]):
                        raise ValueError("random policy must derive from the supplied automatic policy with only layer order changed")
                reasons = list(row["reasons"])
                if scope and (row.get("comparison_scope") != INDEPENDENT_RESIDENT_SCOPE
                              or row.get("selection_contrast") is not False):
                    raise ValueError("point is missing independent resident capacity attribution")
                if not scope and "comparison_scope" in row:
                    raise ValueError("independent point cannot enter a paired result")
                mechanism = mixed if arm != "A" else known_mask and not masks[0]
                if not (execution and mechanism):
                    reasons.append("unverified_graph_overlap_or_arm_residency")
                annotations = []
                if arm == "R" and known_mask:
                    if set(masks[0]) == set(d_mask):
                        annotations.append("no_selection_contrast")
                    elif len(masks[0]) != len(d_mask):
                        annotations.append("different_realized_offload_counts")
                stable = row["stable"] and not reasons
                verified_overload = ("overload_queue_growth" in reasons and set(reasons) <= FLOW_REASONS
                                     and row["flow_balance"]["arrivals_minus_completions"] >= 2)
                status = "steady" if stable else "overload" if verified_overload else "excluded"
                points[key] = dict(arm=arm, target_rps=rate, status=status,
                                   steady_tokens_s=row["steady_tokens_s"] if stable else None,
                                   observed_tokens_s=row["observed_tokens_s"], reasons=reasons,
                                   realized_offloaded_layers=len(masks[0]) if known_mask else None,
                                   policy_pair_sha256=policy["pair_sha"] if policy else None,
                                   annotations=annotations)
            failed_rate = complete.get("failed_rate")
            if failed_rate is not None and failed_rate not in prep.get("history_only_rates", ()):
                key = (arm, failed_rate)
                if key in points:
                    raise ValueError("duplicate measured or failed arm and rate")
                points[key] = dict(arm=arm, target_rps=failed_rate, status="excluded",
                                   steady_tokens_s=None, observed_tokens_s=None,
                                   reasons=["later_point_failed_no_formal_result"])
            for i, rate in enumerate(prep["rates"]):
                if (rate not in prep.get("history_only_rates", ())
                        and (root / f"point-{i:02d}" / "skipped-no-mechanism.json").is_file()):
                    if (arm, rate) in points:
                        raise ValueError("duplicate measured or skipped arm and rate")
                    points[arm, rate] = dict(arm=arm, target_rps=rate, status="excluded",
                                             steady_tokens_s=None, observed_tokens_s=None,
                                             reasons=["precheck_skipped_no_measured_offer"])
    if (not scope and not records["D"]) or not grid:
        raise ValueError("provide a clean D or independent A run and a declared rate grid")
    arms = ("A",) if scope else ARMS
    report = dict(schema="minimax-arrival-curves-v1",
                  identity={k: v for k, v in common.items() if k != "model_path"},
                  points=[points.get((arm, rate), dict(arm=arm, target_rps=rate, status="missing",
                                                     steady_tokens_s=None, observed_tokens_s=None,
                                                     reasons=["no_formal_point_supplied"]))
                          for rate in sorted(grid) for arm in arms],
                  numerical_scope="performance-only; strict numerical parity is unresolved")
    if scope:
        report.update(comparison_scope=INDEPENDENT_RESIDENT_SCOPE, selection_contrast=False,
                      resident_budget_evidence=resident_budgets,
                      status_counts=dict(Counter(point["status"] for point in report["points"])))
    return report


def render(report, prefix):
    if report.get("comparison_scope") == INDEPENDENT_RESIDENT_SCOPE:
        _plot_independent(report["points"], prefix)
        return
    # Existing plotting code draws lines only through stable points and shows
    # independently verified overload as a separate observation marker.
    rows = []
    for row in report["points"]:
        status = row["status"]
        rows.append(dict(row, stable=status == "steady",
                         throughput_status="verified_overload" if status == "overload" else status))
    rates = sorted({row["target_rps"] for row in rows})
    plot(rows, [prefix.with_suffix(".png"), prefix.with_suffix(".pdf")], planned_rates=rates)


def _plot_independent(points, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    rates = [point["target_rps"] for point in points]
    steady = sum(point["status"] == "steady" for point in points)
    if steady:
        ax.plot(rates, [point["steady_tokens_s"] if point["status"] == "steady" else float("nan")
                        for point in points], marker="^", color="#3b5674", label="Qualified steady output")
    overload = [(point["target_rps"], point["observed_tokens_s"]) for point in points
                if point["status"] == "overload"]
    if overload:
        ax.scatter(*zip(*overload), marker="x", color="#924e20", s=65, label="Overload observation")
        for rate, tokens_s in overload:
            ax.annotate(f"{tokens_s:.2f}", (rate, tokens_s), xytext=(0, 8),
                        textcoords="offset points", ha="center", color="#924e20")
    shown = [point["steady_tokens_s"] for point in points if point["status"] == "steady"]
    shown.extend(tokens_s for _, tokens_s in overload)
    ax.set_ylim(0, 1.15 * max(shown, default=1))
    ax.set_xticks(rates)
    ax.set(xlabel="Offered rate target (req/s)", ylabel="Observed SSE decode output (tokens/s)",
           title=f"{steady} steady points · {len(overload)} verified overload observations")
    if steady or overload:
        ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=.25)
    fig.suptitle("MiniMax TP8 independent fully resident capacity (A)", fontweight="bold")
    note = ("Overload points show sustained server queue growth. See JSON for per-rate reasons.\n"
            if overload else "")
    fig.supxlabel(note + "Standalone A sweep. Matched D/R comparison is not shown.", fontsize=9)
    for suffix in (".png", ".pdf"):
        fig.savefig(prefix.with_suffix(suffix), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="private D/A/R run directories with complete point evidence")
    parser.add_argument("--rate", action="append", type=float, default=[], help="show an expected missing rate")
    parser.add_argument("--policy", action="append", nargs=2, type=Path, default=[], metavar=("RUN", "PAIR"),
                        help="pair receipt for a D or R run if it is not beside the elastic config")
    parser.add_argument("--output", type=Path, required=True, help="output prefix for aggregate JSON, PNG and PDF")
    args = parser.parse_args()
    if any(not isfinite(rate) or rate <= 0 for rate in args.rate):
        parser.error("--rate must be finite and positive")
    report = aggregate([root.resolve() for root in args.runs], rates=args.rate,
                       policies={root.resolve(): pair.resolve() for root, pair in args.policy})
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    render(report, args.output)


if __name__ == "__main__":
    main()
