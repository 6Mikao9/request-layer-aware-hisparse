"""Generate three predeclared random MiniMax residency controls for a frozen D/E pair."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random

from benchmarks.minimax_policy_pair import PRESSURE_ONLY, SOURCE_SHA, encoded, sha, validate_ingress_ablation
from runtime.elastic_config import parse

SEEDS = (20261130, 20261131, 20261132)
ELIGIBLE = tuple(range(60))
MODES = {"D": "steady", "E": "smooth"}


def load_pair(pair_path, d_path, e_path):
    pair_bytes = pair_path.read_bytes()
    pair = json.loads(pair_bytes)
    if pair["schema"] != "minimax-controlled-pair-v1" or pair["training_file_sha256"] != SOURCE_SHA:
        raise ValueError("expected a verified-format MiniMax controlled pair")
    if (sorted(pair["order"]) != list(ELIGIBLE) or pair["order_sha256"] != sha(encoded(pair["order"]))
            or pair.get("holdout_result_inputs") != []):
        raise ValueError("pair order or outcome provenance does not match its frozen receipt")
    raw = {}
    resolved = {}
    for arm, path in (("D", d_path), ("E", e_path)):
        config_bytes = path.read_bytes()
        config = json.loads(config_bytes)
        spec = parse(config)
        if not spec.resolved:
            raise ValueError("random controls require explicitly resolved layer lists")
        config_resolved = spec.resolve(ELIGIBLE)
        validate_ingress_ablation(pair, config_resolved)
        if (config_resolved.model != "minimax_m3" or config_resolved.mode != MODES[arm]
                or pair["configs"][arm] != {"file_sha256": sha(config_bytes), "resolved_sha256": config_resolved.digest}
                or tuple(map(tuple, pair["groups"])) != config_resolved.groups):
            raise ValueError(f"{arm} config does not match its frozen pair receipt")
        raw[arm], resolved[arm] = config, config_resolved
    d, e = resolved["D"], resolved["E"]
    for field in ("pinned_resident", "always_offload", "controller"):
        if getattr(d, field) != getattr(e, field):
            raise ValueError(f"D/E does not share {field}")
    if not d.switchable:
        raise ValueError("the pair has no switchable layers to randomize")
    fixed = pair["fixed_level"]
    if fixed is not None:
        if not d.controller["min_level"] == d.controller["initial_level"] == d.max_level == fixed:
            raise ValueError("fixed-level receipt disagrees with the frozen controller")
        experiment = "fixed-level same-offloaded-count"
    else:
        experiment = "automatic-admission separate from fixed-level comparisons"
    for spec in resolved.values():
        if (pair.get("admission_experiment") == PRESSURE_ONLY) != (spec.slo is None and fixed is None):
            raise ValueError("admission experiment differs from the frozen config")
        if pair.get("admission_experiment") == PRESSURE_ONLY and (
            spec.feature("slo_admission") or not spec.feature("throughput_guard")
            or spec.controller["initial_level"] != 0 or spec.controller["min_level"] != 0
            or spec.max_level != len(spec.groups) or spec.memory["precapture_levels"] != "all"
        ):
            raise ValueError("automatic pressure-only config would fail launch validation")
    return pair, sha(pair_bytes), raw, resolved, experiment


def randomized_groups(groups, seed):
    # Canonicalize the layer population so the trained ordering cannot influence
    # the permutation. Pinned, always-offloaded, and implicitly resident IDs are excluded.
    order = sorted(layer for group in groups for layer in group)
    random.Random(seed).shuffle(order)
    result = []
    cursor = 0
    for group in groups:
        result.append(order[cursor:cursor + len(group)])
        cursor += len(group)
    return order, result


def generate(pair_path, d_path, e_path, out):
    pair, pair_digest, originals, resolved, experiment = load_pair(pair_path, d_path, e_path)
    control = resolved["D"]
    fixed = pair["fixed_level"]
    population = set(control.switchable)
    tail = [layer for layer in pair["order"] if layer not in population]
    batches = []
    for seed in SEEDS:
        order, groups = randomized_groups(control.groups, seed)
        files = {}
        configs = {}
        for arm, config in originals.items():
            candidate = deepcopy(config)
            original_order = config["layers"]["eviction_order"]
            candidate["layers"]["eviction_order"] = groups if isinstance(original_order[0], list) else order
            spec = parse(candidate).resolve(ELIGIBLE)
            if spec.groups != tuple(map(tuple, groups)) or any(
                len(spec.offloaded(level)) != len(resolved[arm].offloaded(level)) for level in range(len(groups) + 1)
            ):
                raise ValueError("random permutation changed residency capacity by level")
            payload = encoded(candidate)
            files[f"{arm}.json"] = payload
            configs[arm] = {"file_sha256": sha(payload), "resolved_sha256": spec.digest}
        level = control.controller["initial_level"]
        offloaded = set(control.always_offload).union(*groups[:level])
        receipt = pair | dict(
            configs=configs, order=order + tail, order_sha256=sha(encoded(order + tail)), groups=groups,
            initial_resident_layers=sorted(set(ELIGIBLE) - offloaded),
            order_rule="uniform seeded shuffle of sorted switchable layer IDs without replacement",
            random_residency=dict(
                seed=seed, declared_seeds=list(SEEDS), source_pair_sha256=pair_digest,
                control="only layers.eviction_order changes in each config", holdout_data_read=False,
                sampling="without replacement", report_all_seeds=True, receiver="D steady",
                comparison=experiment,
                fixed_offloaded_layers=len(offloaded) if fixed is not None else None,
            ),
        )
        files["pair.json"] = encoded(receipt)
        batches.append((seed, files))
    out.mkdir(parents=True, exist_ok=False)
    for seed, files in batches:
        directory = out / f"seed-{seed}"
        directory.mkdir()
        for filename, payload in files.items():
            (directory / filename).write_bytes(payload)
    return [out / f"seed-{seed}" for seed in SEEDS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--d-config", type=Path)
    parser.add_argument("--e-config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = generate(args.pair, args.d_config or args.pair.with_name("D.json"),
                     args.e_config or args.pair.with_name("E.json"), args.out)
    print(json.dumps([str(path) for path in paths]))


if __name__ == "__main__":
    main()
