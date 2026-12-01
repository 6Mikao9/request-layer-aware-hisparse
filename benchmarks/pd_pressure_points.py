"""Freeze matched low, medium and high decode batches from per-arm calibration receipts."""
import argparse
import json
from pathlib import Path


ARMS = ("sglang_resident", "sglang_hisparse", "vllm_hybrid", "pr_steady", "pr_smooth")


def pressure_points(capacities):
    if set(capacities) != set(ARMS) or any(type(b) is not int or b < 1 for b in capacities.values()):
        raise ValueError("supply one positive, observed sustainable batch for every arm")
    common = min(capacities.values())
    def tiers(capacity):
        return {"low": 1, "medium": (capacity + 1) // 2, "high": capacity}

    groups = tiers(common)
    arm_tiers = {arm: tiers(capacities[arm]) for arm in ARMS}
    # A small common range cannot support three distinct fixed batches. Run a shared batch once.
    cases = []
    batches = {b for arm in ARMS for b in arm_tiers[arm].values()}
    for b in sorted(batches):
        cases.append({
            "actual_batch": b,
            "common_pressure_labels": [label for label, batch in groups.items() if batch == b],
            "arms_to_test": [arm for arm in ARMS if capacities[arm] >= b],
            "at_observed_capacity": [arm for arm in ARMS if capacities[arm] == b],
        })
    return {"matched_batch": groups, "per_arm_batch": arm_tiers,
            "distinct_common_batches": len(set(groups.values())), "cases": cases}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path, help="JSON object mapping the five arm IDs to observed sustainable B")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    calibration = json.loads(args.calibration.read_bytes())
    result = pressure_points(calibration)
    with args.output.open("x", encoding="utf8") as f:
        json.dump({"calibration": calibration, **result}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
