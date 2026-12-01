"""Derive fixed MiniMax T0 and low-miss T8 calibration pairs from one automatic pair."""

import argparse
from copy import deepcopy
from pathlib import Path

from benchmarks.minimax_policy_pair import PRESSURE_ONLY, encoded, sha, validate_launch
from benchmarks.minimax_random_residency import ELIGIBLE, load_pair
from runtime.elastic_config import parse


def derive(pair_path, d_path, e_path, wave, out):
    pair, source_sha, raw, resolved, _ = load_pair(pair_path, d_path, e_path)
    if (pair["fixed_level"] is not None or pair.get("admission_experiment") != PRESSURE_ONLY
            or "random_residency" in pair or "fixed_calibration" in pair):
        raise ValueError("calibration requires the original automatic pressure-only pair")
    for arm, path in (("D", d_path), ("E", e_path)):
        resources = pair["resources"]
        validate_launch(pair_path, arm, path, wave, resources["mem_fraction"],
                        resources["host_ratio"], resources["host_budget_gib_per_rank"])
    source = resolved["D"]
    if source.offloaded(0) or len(source.offloaded(1)) != 8:
        raise ValueError("source must have no always-offloaded layers and an eight-layer first group")
    if tuple(pair["order"][:len(source.switchable)]) != tuple(source.switchable):
        raise ValueError("source order disagrees with the configured eviction groups")

    outputs = {}
    for level, name in ((0, "T0"), (1, "T8")):
        files, hashes = {}, {}
        for arm, config in raw.items():
            candidate = deepcopy(config)
            candidate.setdefault("controller", {}).update(
                initial_level=level, min_level=level, max_level=level)
            candidate.setdefault("memory", {})["precapture_levels"] = [level]
            spec = parse(candidate).resolve(ELIGIBLE)
            if not (spec.slo is None and not spec.feature("slo_admission")
                    and spec.controller["initial_level"] == spec.controller["min_level"] == spec.max_level == level
                    and spec.precapture_levels() == [level]
                    and spec.offloaded(level) == source.offloaded(level)):
                raise ValueError(f"{arm} does not implement fixed {name} calibration")
            payload = encoded(candidate)
            files[f"{arm}.json"] = payload
            hashes[arm] = {"file_sha256": sha(payload), "resolved_sha256": spec.digest}
        receipt = pair | {
            "fixed_level": level,
            "admission_experiment": "fixed-layer capacity-checked batch; SLO controller not evaluated",
            "initial_resident_layers": sorted(set(ELIGIBLE) - source.offloaded(level)),
            "configs": hashes,
            "fixed_calibration": {"source_pair_sha256": source_sha, "offloaded_layers": 8 * level},
        }
        files["pair.json"] = encoded(receipt)
        outputs[name] = files

    out.mkdir(parents=True, exist_ok=False)
    for name, files in outputs.items():
        target = out / name
        target.mkdir()
        for filename, payload in files.items():
            with (target / filename).open("xb") as handle:
                handle.write(payload)
    return tuple(out / name for name in outputs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--d-config", type=Path)
    parser.add_argument("--e-config", type=Path)
    parser.add_argument("--wave", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    derive(args.pair, args.d_config or args.pair.with_name("D.json"),
           args.e_config or args.pair.with_name("E.json"), args.wave, args.out)


if __name__ == "__main__":
    main()
