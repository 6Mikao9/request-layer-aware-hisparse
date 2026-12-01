"""Run a diagnostic same-TP8 native fixed-B8 reference, or compare all output differences."""

import argparse
import json
import os
from pathlib import Path
import sys


def compare(left, right):
    def read(path):
        rows = json.loads((path / "private-client-outputs.json").read_bytes())
        out = {}
        for r in rows:
            rid = r["rid"] if "rid" in r else r["meta_info"]["id"]
            ids = r["output_ids"]
            if rid in out or len(ids) != 513 or not all(type(i) is int for i in ids):
                raise ValueError("invalid native continuation")
            out[rid] = ids
        return out

    a, b = read(left), read(right)
    if len(a) != 8 or a.keys() != b.keys():
        raise ValueError("different B8 cohorts")
    return {
        k: dict(
            boundary_equal=a[k][0] == b[k][0],
            different_D_ordinals=[i for i in range(1, 513) if a[k][i] != b[k][i]],
        )
        for k in a
    }


def main():
    if sys.argv[1:2] == ["compare"]:
        p = argparse.ArgumentParser()
        p.add_argument("left", type=Path)
        p.add_argument("right", type=Path)
        p.add_argument("--out", required=True, type=Path)
        args = p.parse_args(sys.argv[2:])
        os.umask(0o077)
        result = compare(args.left, args.right)
        with args.out.open("x") as f:
            json.dump(result, f)
        return

    from benchmarks import minimax_pd_steady as steady

    if (
        "--arm" in sys.argv
        or "--capture-native-tp8" in sys.argv
        or "--restore-native-tp8" in sys.argv
    ):
        raise ValueError("this diagnostic owns the native ref role")
    sys.argv.extend(["--arm", "ref", "--capture-native-tp8"])
    command = steady.command
    ref = steady.native_reference

    def diagnostic_command(*args):
        cmd = command(*args)
        i = cmd.index("benchmarks.minimax_resident")
        cmd[i] = "benchmarks.minimax_tp8_fixed_native_worker"
        return cmd

    def diagnostic_ref(a, base, entries, inputs, identity):
        if len(entries) != 8:
            raise ValueError("diagnostic requires frozen B8")
        save = base.save

        def checked_save(path, obj):
            if path.name == "complete.json":
                root = path.parent / "tp8-capsule"
                expected = [
                    [e["rid"], len(ids), proof["first"]]
                    for e, ids, proof in zip(
                        entries, inputs, obj["outputs"], strict=True
                    )
                ]
                for rank in range(8):
                    receipt = json.loads((root / f"native-b8-{rank}.json").read_bytes())
                    if receipt != dict(rank=rank, steps=512, batch=8, ready=expected):
                        raise ValueError("unverified live TP8 fixed-wave reference")
                obj = dict(
                    obj,
                    reference_kind="diagnostic_fixed_native_tp8",
                    fixed_native_verified_steps=512,
                )
            save(path, obj)

        base.save = checked_save
        try:
            return ref(a, base, entries, inputs, identity)
        finally:
            base.save = save

    steady.command = diagnostic_command
    steady.native_reference = diagnostic_ref
    steady.main()


if __name__ == "__main__":
    main()
