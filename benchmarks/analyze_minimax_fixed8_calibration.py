"""Verify and summarize one matched TP8/B32 fixed-layer calibration block."""

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import isfinite, isclose
from pathlib import Path
import re

from benchmarks.minimax_random_residency import randomized_groups
from benchmarks.minimax_tp4_teacher import budget_receipts
from runtime.elastic_config import parse
from runtime.elastic_policy import CostModel, load_profile


BATCH, TP, WARM, STEPS, OUTPUTS = 32, 8, 32, 256, 512
TARGET_BYTES = 43_352_326_144
SEED = 20261130
ARMS = ("T0", "T8", "R8")


def _read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _policy(directory, level):
    receipt, digest = _read(directory / "pair.json")
    config, config_digest = _read(directory / "D.json")
    spec = parse(config).resolve(range(60))
    _require(
        receipt["schema"] == "minimax-controlled-pair-v1"
        and receipt["fixed_level"] == level and receipt["validation_requests"] == BATCH
        and receipt["groups"] == [list(group) for group in spec.groups]
        and receipt["configs"]["D"] == dict(file_sha256=config_digest, resolved_sha256=spec.digest)
        and spec.model == "minimax_m3" and spec.mode == "steady" and spec.slo is None
        and not spec.feature("slo_admission")
        and spec.controller["initial_level"] == spec.controller["min_level"] == spec.max_level == level
        and spec.precapture_levels() == [level] and not spec.offloaded(0)
        and len(spec.offloaded(level)) == 8 * level,
        "policy does not bind the expected fixed D layer set",
    )
    comparable = deepcopy(config)
    for key in ("initial_level", "min_level", "max_level"):
        comparable["controller"].pop(key)
    comparable["memory"].pop("precapture_levels")
    comparable["layers"].pop("eviction_order")
    return receipt, digest, spec, comparable, config_digest


def _fixed_residency(row, level, layers):
    trace = row["transition_trace"]
    _require(row["actual_batch"] == BATCH and row["decode_steps"] == OUTPUTS
             and trace["complete_through"] == OUTPUTS and trace["committed"] == []
             and row["fill_changes"] == [] and row["full_graph_ordinals"] == list(range(1, OUTPUTS + 1)),
             "rank did not retain one placement through all 512 unpadded Graph steps")
    for ordinal, state in ((0, row["import_state"]), (1, trace["first_decode"])):
        _require(state["ordinal"] == ordinal and state["level"] == level and state["fill_pending"] is False
                 and sorted(state["offloaded_layers"]) == layers and state["offloaded_units"] == len(layers)
                 and state["total_units"] == 60, "rank residency differs from the fixed policy")


def _run(directory, policy, level, layers, target_bytes):
    plan, plan_sha = _read(directory / "plan.json")
    summary_path = directory / "complete.json"
    if not summary_path.is_file():
        summary_path = directory / "performance-complete.json"
    summary, summary_sha = _read(summary_path)
    receipt, pair_sha = policy[:2]
    resources = receipt["resources"]
    for record in (plan, summary):
        _require((record["arm"], record["tp_size"], record["batch"], record["steps"]) == ("D", TP, BATCH, STEPS)
                 and record["config_pair_sha256"] == pair_sha and record["identity"] == summary["identity"]
                 and record.get("profiled", False) is False and record.get("timing_qualified", True) is True,
                 "run does not bind a clean TP8 B32 fixed calibration plan")
    cmd = plan["cmd"]
    graph = json.loads(cmd[cmd.index("--cuda-graph-config") + 1])
    _require((plan["warm"], plan["decode_outputs"], summary["warmup_steps"]) == (WARM, OUTPUTS, WARM)
             and graph["decode"] == dict(backend="full", bs=[BATCH])
             and cmd[cmd.index("--max-running-requests") + 1] == str(BATCH)
             and "--disable-overlap-schedule" not in cmd and "--max-total-tokens" not in cmd
             and plan["requested_host_ratio"] == resources["host_ratio"]
             and plan["host_budget_gib_per_rank"] == resources["host_budget_gib_per_rank"]
             and summary["profile_range"] is None and summary["client_outputs_verified"] is True,
             "run has incompatible Graph, budget, or timing settings")
    status = summary["output_consistency"]
    _require((status["status"] == "matching" and summary_path.name == "complete.json")
             or (status["status"] == "suffix_mismatch" and plan["allow_output_differences"] is True
                 and summary_path.name == "performance-complete.json"),
             "run lacks a reference match or an expressly permitted suffix mismatch")

    wave, wave_sha = _read(directory / "wave.json")
    identity = sha256(json.dumps([(entry["sha"], entry["input_sha"]) for entry in wave]).encode()).hexdigest()
    _require(len(wave) == BATCH and identity == summary["identity"], "run does not match its sealed source order")
    outputs = summary["outputs"]
    _require(len(outputs) == BATCH and all(
        (row["rid"], row["count"], row["decode_count"]) == (entry["rid"], OUTPUTS + 1, OUTPUTS)
        and re.fullmatch(r"[a-f0-9]{64}", row["sha256"]) is not None
        for row, entry in zip(outputs, wave, strict=True)), "wrong ordered output proof")
    resident = sorted(set(range(60)) - set(layers))
    prompt_rows = sum(entry["length"] for entry in wave)
    budget_log = directory / "worker/server.log"
    budget = budget_receipts(budget_log, target_bytes, TP)
    _require(budget["status"] == "attested", "fixed GPU KV budget is not attested on all eight ranks")
    digest_list, ranks = [], []
    for rank in range(TP):
        row, digest = _read(directory / "events" / f"steady-rank-{rank}.json")
        _require((row["rank"], row["real_B"], row["start_ordinal"], row["stop_ordinal_exclusive"])
                 == (rank, BATCH, WARM + 1, WARM + STEPS + 1)
                 and row["returned_graphs"] in (OUTPUTS, OUTPUTS + 1)
                 and row["native_overlap"] is True and row["profile_range"] is None
                 and isclose(row["host_elapsed_ms"], (row["host_stop_ns"] - row["host_start_ns"]) / 1e6)
                 and row["outputs"] == outputs, "rank timing or output proof does not match the planned wave")
        _fixed_residency(row, level, layers)
        proof = row["resident_import_proof"]
        _require(proof == summary["resident_import_readback_per_rank"][rank]
                 and proof["requests"] == BATCH and proof["positions_per_layer"] == 4 * BATCH
                 and sorted(proof["layers"]) == resident
                 and proof["tp8_full_readback"]["prompt_rows"] == prompt_rows
                 and sorted(proof["tp8_full_readback"]["layers"]) == resident
                 and proof["tp8_full_readback"]["compared_kv_rows"] == 2 * len(resident) * prompt_rows,
                 "rank is missing full resident history readback")
        ranks.append(row)
        digest_list.append(digest)
    _require(summary["rank_gpu_uuids"] == [row["gpu_uuid"] for row in ranks]
             and len(set(summary["rank_gpu_uuids"])) == TP
             and max(row["host_start_ns"] for row in ranks) < min(row["host_stop_ns"] for row in ranks),
             "rank devices or host clock windows are inconsistent")
    clocks = {}
    for name in ("cuda", "host"):
        field = name + "_elapsed_ms"
        values = [row[field] for row in ranks]
        _require(all(isfinite(value) and value > 0 for value in values)
                 and [row[field] for row in summary["rank_clocks_ms"]] == values
                 and isclose(summary[name + "_tokens_per_s"], 1000 * BATCH * STEPS / max(values)),
                 "summary timing differs from rank receipts")
        clocks[name] = dict(elapsed_ms_by_rank=values, slowest_rank_step_ms=max(values) / STEPS,
                            tokens_per_s=1000 * BATCH * STEPS / max(values))
    capacities = {}
    for phase in ("release", "end"):
        key = "capacity_at_" + phase
        rows = [row[key] for row in ranks]
        _require(rows == summary[key] and all(row["active_level"] == level
                 and row["device_main_and_index_bytes"] > 0 and row["host_main_bytes"] > 0
                 and row["active_logical_rows"] > 0 for row in rows), "rank pool capacity is inconsistent")
        capacities[phase] = {key: [row[key] for row in rows] for key in (
            "device_main_and_index_bytes", "host_main_bytes", "active_logical_rows", "active_hot_rows",
        )}
    sse = summary.get("client_cadence")
    _require(not plan["stream"] or sse is not None, "missing planned SSE timing")
    return dict(
        plan_sha256=plan_sha, summary_sha256=summary_sha, private_wave_sha256=wave_sha,
        rank_sha256=digest_list, server_log_sha256=sha256(budget_log.read_bytes()).hexdigest(),
        policy_pair_sha256=pair_sha, config_sha256=policy[4],
        offloaded_layers=layers, budget=budget, capacity=capacities, clocks=clocks,
        output_consistency=dict(status=status["status"], matching_requests=status["matching_requests"],
                                independent_native_reference_verified=summary["independent_native_reference_verified"]),
        sse=None if sse is None else {key: sse[key] for key in (
            "actual_window_received_tokens", "actual_window_received_tokens_s",
            "coalesced_interior_boundaries", "wave_frontiers_complete",
        )},
    ), (summary, plan, [entry["length"] for entry in wave])


def _model_args(plan):
    # Policy path and port are per-process. Compare every other service argument.
    command = plan["cmd"]
    args = command[command.index("--model-path"):]
    if "--port" in args:
        index = args.index("--port")
        return args[:index] + args[index + 2:]
    return args


def _private_outputs(directory, proofs):
    path = directory / "private-client-outputs.json"
    if not path.is_file():
        return None
    rows, _ = _read(path)
    _require(len(rows) == len(proofs), "private output count differs from terminal proofs")
    continuation = []
    for row, proof in zip(rows, proofs, strict=True):
        ids = row["output_ids"]
        _require(row["rid"] == proof["rid"] and len(ids) == proof["count"]
                 and ids[0] == proof["first"], "private output identity differs from terminal proof")
        suffix = ids[1:]
        digest = sha256(json.dumps(suffix, separators=(",", ":")).encode()).hexdigest()
        _require(digest == proof["sha256"], "private output suffix differs from terminal proof")
        continuation.append(suffix)
    return continuation


def _suffix_comparison(left, right, left_raw, right_raw):
    pairs = list(zip(left, right, strict=True))
    _require(all((a["rid"], a["first"]) == (b["rid"], b["first"]) for a, b in pairs),
             "run request order or P boundary differs across arms")
    equal = sum(a["sha256"] == b["sha256"] for a, b in pairs)
    first_difference = None
    if left_raw is not None and right_raw is not None:
        first_difference = Counter()
        for a, b in zip(left_raw, right_raw, strict=True):
            for ordinal, (x, y) in enumerate(zip(a, b, strict=True), 1):
                if x != y:
                    first_difference[ordinal] += 1
                    break
    return dict(compared_requests=len(pairs), exact_decode_suffix_matches=equal,
                differing_decode_suffixes=len(pairs) - equal,
                first_divergence_by_decode_ordinal=None if first_difference is None
                else dict(sorted(first_difference.items())))


def analyze(root, *, run_dirs=None, policy_dirs=None, target_bytes=TARGET_BYTES):
    run_dirs = run_dirs or [root / name for name in ARMS]
    policy_dirs = policy_dirs or [root / "policies/T0", root / "policies/T8", root / f"random/seed-{SEED}"]
    policies = [_policy(path, level) for path, level in zip(policy_dirs, (0, 1, 1), strict=True)]
    t0, t8, random8 = [policy[0] for policy in policies]
    _require(t0["fixed_calibration"]["source_pair_sha256"] == t8["fixed_calibration"]["source_pair_sha256"]
             and t0["groups"] == t8["groups"]
             and random8["random_residency"]["source_pair_sha256"] == policies[1][1]
             and random8["random_residency"]["seed"] == SEED
             and random8["groups"] == randomized_groups(t8["groups"], SEED)[1]
             and all(policy[3] == policies[0][3] for policy in policies)
             and all(receipt["resources"] == t0["resources"] and
                     receipt["validation_wave_sha256"] == t0["validation_wave_sha256"]
                     for receipt in (t8, random8)), "fixed policies are not matched or random seed differs")

    reports, identities = {}, []
    for label, directory, policy, level in zip(ARMS, run_dirs, policies, (0, 1, 1), strict=True):
        layers = sorted(policy[2].offloaded(level))
        reports[label], identity = _run(directory, policy, level, layers, target_bytes)
        identities.append(identity)
    original, original_plan, lengths = identities[0]
    for summary, plan, wave_lengths in identities[1:]:
        _require(wave_lengths == lengths and all(summary[key] == original[key] for key in (
            "identity", "tp8_capsule_sha256", "rank_gpu_uuids",
        )) and all(plan.get(key) == original_plan.get(key) for key in (
            "bounds", "stream", "allow_output_differences", "requested_projection_backend", "marlin_extension_sha256",
        )) and _model_args(plan) == _model_args(original_plan),
                 "run capsule, wave, hardware, or launch settings differ")
    context_rows = sum(lengths) / BATCH + (WARM + 1 + WARM + STEPS) / 2
    for label, policy in zip(ARMS, policies, strict=True):
        cost = CostModel(load_profile(policy[2], Path(__file__).resolve().parents[1]))
        reports[label]["predicted_offload_step_ms"] = cost.offload_ms(
            reports[label]["offloaded_layers"], BATCH, context_rows)
    suffixes = {label: identity[0]["outputs"] for label, identity in zip(ARMS, identities, strict=True)}
    private_outputs = {label: _private_outputs(directory, suffixes[label])
                       for label, directory in zip(ARMS, run_dirs, strict=True)}
    contrasts, suffix_comparisons = {}, {}
    for left, right in (("T8", "T0"), ("R8", "T0"), ("R8", "T8")):
        a, b = reports[left], reports[right]
        predicted = a["predicted_offload_step_ms"] - b["predicted_offload_step_ms"]
        observed = {name: a["clocks"][name]["slowest_rank_step_ms"] - b["clocks"][name]["slowest_rank_step_ms"]
                    for name in ("cuda", "host")}
        key = f"{left}_minus_{right}"
        contrasts[key] = dict(predicted_step_ms=predicted, observed_step_ms=observed,
                              cuda_prediction_residual_ms=observed["cuda"] - predicted)
        suffix_comparisons[key] = _suffix_comparison(
            suffixes[left], suffixes[right], private_outputs[left], private_outputs[right])
    all_arm_matches = sum(
        t0["sha256"] == t8["sha256"] == r8["sha256"]
        for t0, t8, r8 in zip(*(suffixes[label] for label in ARMS), strict=True)
    )
    return dict(schema="minimax-fixed8-calibration-v1", wave_identity_sha256=original["identity"],
                capsule_sha256=original["tp8_capsule_sha256"], wave_spec_sha256=t0["validation_wave_sha256"],
                gpu_kv_target_bytes=target_bytes, tp_size=TP, batch=BATCH, ordinals=[WARM + 1, WARM + STEPS],
                profile_context_rows=context_rows, interval="one fixed wave per arm; point estimates, no confidence interval",
                equal_device_pool_bytes=all(
                    reports[label]["capacity"][phase]["device_main_and_index_bytes"]
                    == reports["T0"]["capacity"][phase]["device_main_and_index_bytes"]
                    for label in ARMS[1:] for phase in ("release", "end")
                ),
                arms=reports, contrasts=contrasts, cross_arm_suffix_comparisons=suffix_comparisons,
                all_three_arm_exact_decode_suffix_matches=all_arm_matches,
                logit_parity_measured=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run-dirs", nargs=3, type=Path, metavar=("T0", "T8", "R8"))
    parser.add_argument("--policy-dirs", nargs=3, type=Path, metavar=("T0", "T8", "R8"))
    parser.add_argument("--target-bytes", type=int, default=TARGET_BYTES)
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.root, run_dirs=args.run_dirs, policy_dirs=args.policy_dirs,
                             target_bytes=args.target_bytes), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
