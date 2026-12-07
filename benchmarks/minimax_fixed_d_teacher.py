"""Compare private same-prefix TP8 B32 fixed-D calibration runs."""

import argparse
import json
from pathlib import Path

from benchmarks import minimax_pd_steady as steady
from benchmarks import minimax_tp4_teacher as teacher
from benchmarks.analyze_minimax_fixed8_calibration import (
    BATCH, SEED, TP, _fixed_residency, _model_args, _policy,
)
from benchmarks.analyze_minimax_fixed8_writeback import FLAGS, _ablation
from benchmarks.minimax_random_residency import randomized_groups


def fixed_policies(baseline, candidate, mode):
    if mode == "t8-wb":
        return _ablation(baseline, candidate), dict.fromkeys(FLAGS, [False, True])
    if mode == "t8-r8":
        left, right = (_policy(path, 1) for path in (baseline, candidate))
        source, random = left[0], right[0]
        control = random.get("random_residency", {})
        if ("random_residency" in source or control.get("source_pair_sha256") != left[1]
                or control.get("seed") != SEED
                or random["groups"] != randomized_groups(source["groups"], SEED)[1]
                or left[2].offloaded(1) == right[2].offloaded(1)
                or left[3] != right[3]
                or any(source[key] != random[key] for key in (
                    "training_file_sha256", "validation_wave_sha256", "resources",
                ))):
            raise ValueError("R8 must be the matching T8 random control for seed 20261130")
        return (left, right), {}
    if mode != "t0-t8":
        raise ValueError("unknown fixed D comparison")
    policies = (_policy(baseline, 0), _policy(candidate, 1))
    left, right = policies
    same_fields = ("training_file_sha256", "validation_wave_sha256", "resources", "order", "groups")
    if left[3] != right[3] or any(left[0][key] != right[0][key] for key in same_fields):
        raise ValueError("fixed D configs differ beyond the declared level change")
    return policies, {}


def bound_ranks(log_path, config, file_sha):
    ranks = {}
    canonical = json.loads(json.dumps(config.as_dict()))
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if '"hisparse_elastic_bound"' not in line:
                continue
            row = json.loads("{" + line.partition("{")[2])
            rank = row.get("rank")
            if (row.get("event") != "hisparse_elastic_bound" or type(rank) is not int
                    or rank not in range(TP) or rank in ranks or row.get("tp_size") != TP
                    or row.get("config_file_sha256") != file_sha or row.get("config_sha256") != config.digest
                    or row.get("resolved_config") != canonical):
                raise ValueError("invalid fixed D worker configuration receipt")
            fields = ("physical_chunks", "chunk_bytes", "physical_pool_scope", "index_stock_bytes")
            if any(key not in row for key in fields):
                raise ValueError("missing fixed D physical pool evidence")
            ranks[rank] = {key: row[key] for key in fields}
    if set(ranks) != set(range(TP)):
        raise ValueError("missing fixed D worker configuration ranks")
    return [ranks[rank] for rank in range(TP)]


def verify_placement(row, rank, level, layers):
    _fixed_residency(row, level, layers)
    if (row["rank"] != rank or row["native_overlap"] is not True or row["actual_batch"] != BATCH
            or row["real_B"] != BATCH
            or row["resident_import_proof"]["tp8_full_readback"]["layers"]
            != sorted(set(range(60)) - set(layers))):
        raise ValueError("fixed D rank lacks full Graph, overlap or layer placement proof")


def compare(baseline, candidate, baseline_policy, candidate_policy, mode):
    roots = (baseline, candidate)
    levels = (0 if mode == "t0-t8" else 1, 1)
    policies, changes = fixed_policies(baseline_policy, candidate_policy, mode)
    plans = [teacher.read(root / "plan.json") for root in roots]
    cfgs = [teacher.read(root / "teacher/config.json") for root in roots]
    work_keys = ("identity", "decode_outputs", "sglang_max_new_tokens", "steps", "warm",
                 "stream", "host_budget_gib_per_rank", "requested_host_ratio")
    if (any(plans[0][key] != plans[1][key] for key in work_keys)
            or _model_args(plans[0]) != _model_args(plans[1])):
        raise ValueError("fixed D runs differ in launch settings or decode work")
    execution = teacher.verify_execution(roots, cfgs, False)
    if execution["status"] != "attested":
        raise ValueError("fixed D requires an attested fixed KV budget on all eight ranks")
    placements = []
    for root, plan, cfg, level, policy in zip(roots, plans, cfgs, levels, policies, strict=True):
        receipt, pair_sha, config, _, file_sha = policy
        layers = sorted(config.offloaded(level))
        capsule = cfg.get("tp8_capsule_sha256")
        if ((plan["arm"], plan["tp_size"], plan["batch"], plan["decode_outputs"], plan["sglang_max_new_tokens"])
                != ("D", TP, BATCH, 512, 513) or cfg["identity"] != plan["identity"]
                or plan["config_pair_sha256"] != pair_sha
                or plan["host_budget_gib_per_rank"] != receipt["resources"]["host_budget_gib_per_rank"]
                or plan["requested_host_ratio"] != receipt["resources"]["host_ratio"]
                or not capsule
                or cfg.get("teacher_source_arm") != "ref" or not cfg.get("graph_input_proof")
                or cfg["execution"]["steady_residency_env"] != "1"):
            raise ValueError("fixed D requires TP8 B32 native-reference Graph and residency proofs")
        physical_pool = bound_ranks(root / "worker/server.log", config, file_sha)
        entries = teacher.read(root / "wave.json")
        if (steady.wave_identity(entries, TP) != cfg["identity"]
                or [(entry["rid"], entry["length"], entry["input_sha"]) for entry in entries]
                != list(zip(cfg["rids"], cfg["lengths"], cfg["input_sha"], strict=True))):
            raise ValueError("fixed D wave differs from the teacher prefix inputs")
        checked = steady.collect(root / "events", entries, plan["steps"], "D", capsule, tp_size=TP, warm=plan["warm"])
        for rank in range(TP):
            verify_placement(teacher.read(root / "events" / f"steady-rank-{rank}.json"), rank, level, layers)
        placements.append(dict(level=level, offloaded_layers=layers, config_sha256=config.digest,
                               config_file_sha256=file_sha, rank_gpu_uuids=checked["rank_gpu_uuids"],
                               physical_pool_per_rank=physical_pool))
    if any(placements[0][key] != placements[1][key] for key in ("rank_gpu_uuids", "physical_pool_per_rank")):
        raise ValueError("fixed D runs differ in actual GPU placement or physical pool")
    if mode == "t8-wb" and any(execution["actual"][0][key] != execution["actual"][1][key] for key in (
        "max_total_num_tokens_per_rank", "max_running_requests_per_rank",
    )):
        raise ValueError("fixed T8 writeback runs differ in actual pool configuration")
    return teacher.compare(*roots, fixed_d=True) | {
        "fixed_d_mode": mode, "placements": placements, "writeback_feature_changes": changes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("t0-t8", "t8-wb", "t8-r8"), required=True)
    for name in ("baseline", "candidate", "baseline-policy", "candidate-policy"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(args.baseline, args.candidate, args.baseline_policy, args.candidate_policy, args.mode)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
