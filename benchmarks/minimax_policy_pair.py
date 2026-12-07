"""Freeze matched MiniMax steady/smooth policies from historical train-only miss counts."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from runtime.elastic_config import parse

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/a100-minimax-20261122.json"
SOURCE_SHA = "058aa202f371eaede8f798971a1ee3afafc9bd5144d3d0d6ad19edfd63409cc4"
PRESSURE_ONLY = "automatic memory-capacity pressure; SLO admission disabled and not evaluated"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def train_order():
    raw = SOURCE.read_bytes()
    if sha(raw) != SOURCE_SHA:
        raise ValueError("historical calibration digest differs")
    data = json.loads(raw)
    windows = data["calibration"]
    if [w["input_ki_tokens"] for w in windows] != ["8-16", "16-32", "64-128"] or data[
        "tensor_parallel"
    ] != 8:
        raise ValueError("unexpected historical calibration layout")
    totals = {layer: [[0, 0] for _ in range(8)] for layer in range(60)}
    profile = {}
    for w in windows:
        rates = {}
        for row in w["counts_on_layers"]:
            layer = row["layer"]
            if (
                layer in rates
                or layer not in totals
                or len(row["selected"]) != 8
                or len(row["misses"]) != 8
            ):
                raise ValueError("missing or duplicate rank/layer count")
            ratios = []
            for rank, (miss, selected) in enumerate(
                zip(row["misses"], row["selected"])
            ):
                if not 0 <= miss <= selected or selected <= 0:
                    raise ValueError("unusable training counts")
                totals[layer][rank][0] += miss
                totals[layer][rank][1] += selected
                ratios.append(Fraction(miss, selected))
            rates[layer] = float(max(ratios))
        if len(rates) != 60:
            raise ValueError("incomplete training window")
        profile[str(1024 * int(w["input_ki_tokens"].split("-")[1]))] = {
            str(k): v for k, v in rates.items()
        }
    order = sorted(totals, key=lambda l: (max(Fraction(m, n) for m, n in totals[l]), l))
    return order, profile


def validation_origin(scan, rids):
    if scan is None:
        return {
            "status": "historical calibration with unknown overlap",
            "issue_overlap_verified": False,
        }
    from benchmarks.project_open_swe import REV as revision
    from benchmarks.project_open_swe import SOURCE as repo

    targets = set(rids)
    matched = {}
    with scan.open("rb") as source:
        for line in source:
            row = json.loads(line)
            rid = "tp4-" + row["input_sha256"][:24]
            if rid not in targets:
                continue
            if (
                rid in matched
                or row["split"] != "validation"
                or row["source"]["repo"] != repo
                or row["source"]["revision"] != revision
                or not row["source_tag"]
            ):
                raise ValueError("Open-SWE validation source binding failed")
            matched[rid] = row["source_tag"]
    if set(matched) != targets or len(set(matched.values())) != len(targets):
        raise ValueError("missing or duplicate Open-SWE validation source")
    return {
        "status": "distinct dataset from historical SWE-agent calibration; cross-dataset issue overlap unknown",
        "issue_overlap_verified": False,
        "source": repo,
        "revision": revision,
        "matched": len(targets),
        "source_tags_sha256": sha(encoded(sorted(matched.values()))),
    }


def generate(args):
    quota = getattr(args, "resident_ingress_block_quota", 2)
    if type(quota) is not int or quota not in (2, 8, 16):
        raise ValueError("resident_ingress_block_quota must be 2, 8 or 16")
    wave = json.loads(args.heldout_wave.read_bytes())
    rids = wave["rids"]
    if (
        wave["split"] != "validation"
        or not isinstance(rids, list)
        or not rids
        or len(set(rids)) != len(rids)
    ):
        raise ValueError("expected a sealed validation wave of distinct producer IDs")
    order, profile = train_order()
    if not 1 <= args.managed <= 60 or not 1 <= args.group_size <= args.managed:
        raise ValueError("invalid managed-layer count or group size")
    if (
        not 0 < args.mem_fraction < 1
        or args.host_ratio < 1
        or (
            args.host_budget_gib_per_rank is not None
            and not 0 < args.host_budget_gib_per_rank < float("inf")
        )
    ):
        raise ValueError("invalid shared resource contract")
    groups = [
        order[i : min(i + args.group_size, args.managed)]
        for i in range(0, args.managed, args.group_size)
    ]
    level = args.fixed_level if args.fixed_level is not None else args.initial_level
    fixed_diagnostic = getattr(args, "fixed_batch_diagnostic", False)
    pressure_only = getattr(args, "pressure_only", False)
    if pressure_only and (args.fixed_level is not None or fixed_diagnostic):
        raise ValueError("pressure-only mode is incompatible with fixed-level or fixed-batch diagnostics")
    if pressure_only and args.initial_level not in (None, 0):
        raise ValueError("pressure-only mode starts at level 0")
    if fixed_diagnostic and args.fixed_level is None:
        raise ValueError("fixed-batch diagnostics require a frozen level")
    if args.fixed_level is not None and args.initial_level not in (
        None,
        args.fixed_level,
    ):
        raise ValueError("fixed and initial level differ")
    level = 0 if level is None else level
    if not 0 <= level <= len(groups):
        raise ValueError("level outside the frozen groups")
    controller = {
        "initial_level": level,
        "min_level": level if args.fixed_level is not None else 0,
        "max_level": level if args.fixed_level is not None else len(groups),
        "interval_steps": args.interval_steps,
        "dwell_steps": args.dwell_steps,
        "horizon_steps": 64,
        "backfill_gbps": args.backfill_gbps,
    }
    common = {
        "schema": "hisparse-elastic-v1",
        "model": "minimax_m3",
        "layers": {
            "eviction_order": groups,
            "pinned_resident": order[args.managed :],
            "always_offload": [],
        },
        "slo": {"tpot_ms": args.slo_ms, "tail_factor": 1.15, "margin_ms": 2.0},
        "controller": controller,
        "memory": {
            "precapture_levels": [level] if args.fixed_level is not None else "all"
        },
        "features": {"stale_hits": False},
        "profile": {"miss_rate": profile},
    }
    if fixed_diagnostic or pressure_only:
        # Measure a declared, capacity-checked batch before fitting an SLO model.
        # The uncalibrated model otherwise fails closed at B1. Keep the actual
        # memory/operating-point guard; this is not an SLO-admission result.
        common["slo"] = None
        common["features"]["slo_admission"] = False
    if quota != 2:
        common["resident_ingress_block_quota"] = quota
    baseline_index_vmm = getattr(args, "baseline_index_vmm", False)
    if baseline_index_vmm:
        common["features"].update(index_vmm=True, resident_fused_store=True, write_through=False)
    files = {}
    config_hashes = {}
    for arm, mode in (("D", "steady"), ("E", "smooth")):
        config = {**common, "mode": mode}
        if arm == "E" and baseline_index_vmm:
            config["features"] = common["features"] | {"resident_fastpath": True}
        resolved = parse(config).resolve(range(60))
        payload = encoded(config)
        files[arm + ".json"] = payload
        config_hashes[arm] = {
            "file_sha256": sha(payload),
            "resolved_sha256": resolved.digest,
        }
    receipt = {
        "schema": "minimax-controlled-pair-v1",
        "training_source": SOURCE.relative_to(ROOT).as_posix(),
        "training_file_sha256": SOURCE_SHA,
        "training_selector": "calibration[*].counts_on_layers",
        "training_bins_ki": ["8-16", "16-32", "64-128"],
        "order_rule": "pool counts across training bins for each rank; sort by max rank misses/selected then layer id",
        "training_provenance": "Historical Nov 22 train waves; aggregate has no issue IDs for an independent source-overlap audit.",
        "validation_wave_sha256": sha(args.heldout_wave.read_bytes()),
        "validation_requests": len(rids),
        "validation_origin": validation_origin(args.open_swe_scan, rids),
        "holdout_result_inputs": [],
        "order": order,
        "order_sha256": sha(encoded(order)),
        "groups": groups,
        "initial_resident_layers": sorted(
            set(range(60)) - set().union(*groups[:level])
        ),
        "fixed_level": args.fixed_level,
        "admission_experiment": PRESSURE_ONLY if pressure_only else (
            "fixed-layer capacity-checked batch; SLO controller not evaluated"
            if fixed_diagnostic else "SLO-controlled admission"),
        "configs": config_hashes,
        "resources": {
            "mem_fraction": args.mem_fraction,
            "host_ratio": args.host_ratio,
            "host_budget_gib_per_rank": args.host_budget_gib_per_rank,
        },
    }
    if quota != 2:
        receipt["pd_resident_ingress_ablation"] = {"block_quota": quota}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, body in files.items():
        (args.out / name).write_bytes(body)
    (args.out / "pair.json").write_bytes(encoded(receipt))
    return receipt


def validate_ingress_ablation(receipt, resolved):
    quota = resolved.resident_ingress_block_quota
    key = "pd_resident_ingress_ablation"
    metadata = receipt.get(key)
    valid = (key not in receipt if quota == 2 else
             type(metadata) is dict and type(metadata.get("block_quota")) is int
             and metadata == {"block_quota": quota})
    if not valid:
        raise ValueError("PD resident ingress ablation differs from the frozen config")


def validate_launch(pair, arm, config, wave, mem_fraction, host_ratio, host_budget):
    receipt = json.loads(pair.read_bytes())
    config_bytes = config.read_bytes()
    if (
        receipt["schema"] != "minimax-controlled-pair-v1"
        or receipt["validation_wave_sha256"] != sha(wave.read_bytes())
        or receipt["configs"][arm]["file_sha256"] != sha(config_bytes)
        or receipt["training_file_sha256"] != SOURCE_SHA
        or receipt["resources"]
        != {
            "mem_fraction": mem_fraction,
            "host_ratio": 2 if host_ratio is None else host_ratio,
            "host_budget_gib_per_rank": host_budget,
        }
    ):
        raise ValueError(
            "launch differs from frozen policy, validation wave or resource contract"
        )
    resolved = parse(json.loads(config_bytes)).resolve(range(60))
    validate_ingress_ablation(receipt, resolved)
    if resolved.digest != receipt["configs"][arm]["resolved_sha256"]:
        raise ValueError("launch differs from frozen resolved config")
    pressure_only = resolved.slo is None and receipt["fixed_level"] is None
    if (receipt.get("admission_experiment") == PRESSURE_ONLY) != pressure_only:
        raise ValueError("pressure-only launch differs from the admission experiment")
    if pressure_only and (
        resolved.mode != {"D": "steady", "E": "smooth"}[arm]
        or resolved.feature("slo_admission")
        or not resolved.feature("throughput_guard")
        or resolved.controller["initial_level"] != 0
        or resolved.controller["min_level"] != 0
        or resolved.max_level != len(resolved.groups)
        or resolved.memory["precapture_levels"] != "all"
    ):
        raise ValueError("pressure-only launch lacks its automatic capacity policy")
    return sha(pair.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--open-swe-scan",
        type=Path,
        help="bind each TP4 RID to pinned validation selected.private.jsonl records",
    )
    p.add_argument("--heldout-wave", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--managed", type=int, default=48)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--initial-level", type=int)
    levels = p.add_mutually_exclusive_group()
    levels.add_argument("--fixed-level", type=int)
    levels.add_argument("--pressure-only", action="store_true",
                        help="start at level 0 and select offloaded layers automatically, without SLO admission")
    p.add_argument("--fixed-batch-diagnostic", action="store_true",
                   help="only with --fixed-level: measure before SLO calibration; retain capacity guards")
    p.add_argument("--slo-ms", type=float)
    p.add_argument("--baseline-index-vmm", action="store_true",
                   help="freeze the verified MiniMax index VMM and resident store baseline features")
    p.add_argument("--resident-ingress-block-quota", type=int, choices=(2, 8, 16), default=2,
                   help="PD resident ingress ablation for both arms; 2 preserves the stock transfer")
    p.add_argument("--dwell-steps", type=int, default=512)
    p.add_argument("--interval-steps", type=int, default=8)
    p.add_argument("--backfill-gbps", type=float, default=6.0)
    p.add_argument("--mem-fraction", type=float, default=0.94)
    p.add_argument("--host-ratio", type=int, default=2)
    p.add_argument("--host-budget-gib-per-rank", type=float)
    args = p.parse_args()
    if not args.pressure_only and args.slo_ms is None:
        p.error("--slo-ms is required unless --pressure-only is set")
    if args.pressure_only and args.fixed_batch_diagnostic:
        p.error("--pressure-only is incompatible with --fixed-batch-diagnostic")
    generate(args)


if __name__ == "__main__":
    main()
