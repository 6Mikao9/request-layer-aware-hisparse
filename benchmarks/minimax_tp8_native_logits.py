"""Collect a passive fixed-B8 native reference and compare one paired teacher-forced A."""

import argparse
import json
import os
from pathlib import Path
import sys

from benchmarks.minimax_tp8_teacher import (
    changed,
    metrics,
    probes,
    read,
    validate_terminal,
)


def setup():
    from benchmarks import minimax_pd_steady as steady
    from benchmarks import minimax_tp8_fixed_native as fixed

    ref = steady.native_reference

    def passive(a, base, entries, inputs, identity):
        service, save = base.service, base.save

        def observe(cmd, env, worker, port):
            root = a.out.resolve() / "teacher-native"
            root.mkdir()
            config = dict(
                passive=True,
                out=str(root),
                arm="native",
                probes=probes(),
                lengths=[len(row) for row in inputs],
                rids=[e["rid"] for e in entries],
            )
            path = root / "config.json"
            save(path, config)
            probe = Path(__file__).resolve().parent / "minimax_teacher_probe"
            return service(
                cmd,
                dict(
                    env,
                    MM_TEACHER_CONFIG=str(path),
                    PYTHONPATH=str(probe) + os.pathsep + env["PYTHONPATH"],
                ),
                worker,
                port,
            )

        def verified(path, obj):
            if path.name == "complete.json":
                validate_terminal(path.parent / "teacher-native")
            save(path, obj)

        base.service, base.save = observe, verified
        try:
            return ref(a, base, entries, inputs, identity)
        finally:
            base.service, base.save = service, save

    steady.native_reference = passive
    fixed.main()


def compare(native, imported, out):
    import torch

    source = read(native / "complete.json")
    controls = read(native / "private-client-outputs.json")
    left = native / "teacher-native"
    right = imported / "teacher"
    a, b = read(left / "config.json"), read(right / "config.json")
    if (
        source["reference_kind"] != "diagnostic_fixed_native_tp8"
        or b["arm"] != "A"
        or source["tp8_capsule_sha256"] != b["capsule"]
        or not a["passive"]
        or read(imported / "teacher-complete.json")
        != dict(arm="A", capsule=b["capsule"], steps=512, diagnostic_only=True)
        or a["rids"] != [r["meta_info"]["id"] for r in controls]
        or b["tokens"] != [r["output_ids"] for r in controls]
        or any(a[k] != b[k] for k in ("lengths", "rids", "probes"))
    ):
        raise ValueError(
            "pair differs in actual captured state, teacher sequence or B8"
        )
    for directory in (left, right):
        validate_terminal(directory)
    with out.open("x") as f:
        for step in a["probes"]:
            differences = []
            for rank in range(8):
                data = [
                    torch.load(
                        root / f"{step:03}-raw-{rank}.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                    for root in (left, right)
                ]
                if any((d["rank"], d["step"]) != (rank, step) for d in data):
                    raise ValueError("wrong evidence")
                keys = [(d["logits_sha256"], d["logits_dtype"]) for d in data]
                choices = [
                    read(root / f"{step:03}-natural-{rank}.json")
                    for root in (left, right)
                ]
                if rank == 0:
                    base_keys = keys
                    base_choices = choices
                    report = metrics(data[0]["logits"], data[1]["logits"])
                    if choices[0] != [r["output_ids"][step] for r in controls]:
                        raise ValueError(
                            "passive trace differs from real native continuation"
                        )
                    for d, choice in zip(data, choices, strict=True):
                        scores = d["logits"]
                        if not torch.equal(
                            scores[torch.arange(8), choice], scores.amax(-1)
                        ):
                            raise ValueError(
                                "native choice differs from measured logits argmax"
                            )
                elif keys != base_keys or choices != base_choices:
                    raise ValueError(
                        "inconsistent TP full vocabulary scores or sampler"
                    )
                delta = changed(
                    data[0]["blocks"], data[1]["blocks"], a["lengths"], step
                )
                if delta:
                    differences.append(dict(rank=rank, changes=delta))
            f.write(
                json.dumps(
                    dict(
                        step=step,
                        native_vs_A=report,
                        natural_choices=base_choices,
                        changed_sparse_rows=differences,
                    )
                )
                + "\n"
            )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["compare"]:
        p = argparse.ArgumentParser()
        for name in ("native", "imported", "out"):
            p.add_argument("--" + name, type=Path, required=True)
        a = p.parse_args(sys.argv[2:])
        compare(a.native, a.imported, a.out)
    else:
        setup()
