"""Build a fixed-initial-level DeepSeek V4 PD arm from checkpoint C4 layer metadata."""

import argparse
import json
from pathlib import Path

from runtime.elastic_config import parse


BASE = (
    Path(__file__).resolve().parents[1]
    / "runtime/fixtures/elastic/dsv4_flash_steady.json"
)


def make(checkpoint, mode, level, fixed):
    ratios = checkpoint["compress_ratios"][: checkpoint["num_hidden_layers"]]
    if (
        len(ratios) != checkpoint["num_hidden_layers"]
        or set(ratios) - {0, 4, 128}
        or not {4, 128} <= set(ratios)
    ):
        raise ValueError("requires full V4 Flash per-layer compress_ratios")
    eligible = [i for i, ratio in enumerate(ratios) if ratio == 4]
    config = json.loads(BASE.read_text())
    config["mode"] = mode
    config["controller"]["initial_level"] = level
    if fixed:
        config["controller"].update(min_level=level, max_level=level)
        config["memory"] = {"precapture_levels": [level]}
    resolved = parse(config).resolve(eligible)
    return config, {
        "mode": mode,
        "initial_level": level,
        "fixed": fixed,
        "c4_hot": sorted(resolved.offloaded(level)),
        "c4_resident": sorted(set(eligible) - resolved.offloaded(level)),
        "c128_device": [i for i, r in enumerate(ratios) if r == 128],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--mode", choices=["steady", "smooth"], required=True)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config, plan = make(
        json.loads(args.model_config.read_text()), args.mode, args.level, args.fixed
    )
    with args.out.open("x") as file:
        json.dump(config, file, indent=2)
    print(json.dumps(plan))


if __name__ == "__main__":
    main()
