"""Diagnostic-only same-capsule, exact-prefix TP8 A-repeat and candidate comparisons."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def probes():
    raw = os.environ.get("MM_TEACHER_STEPS")
    selected = sorted(set(map(int, raw.split(",")))) if raw else list(range(1, 513))
    if not selected or selected[0] < 1 or selected[-1] > 512:
        raise ValueError("probe ordinals must be 1..512")
    return selected


def validate_terminal(root):
    for rank in range(8):
        if read(root / f"terminal-{rank}.json") != dict(
            rank=rank, forwards=512, samples=512
        ):
            raise ValueError("missing verified native forward/sampler coverage")


def setup():
    from benchmarks import minimax_pd_steady as steady

    base_run = steady.run

    def instrument_run(a, runner):
        if not a.restore_native_tp8 or a.reference is None or a.arm not in "ABDE":
            raise ValueError(
                "teacher requires native TP8 restore on A/B/D/E and its reference"
            )
        base = runner.base
        service = base.service
        save = base.save

        def instrument_service(cmd, env, worker, port):
            entries = read(Path(env["MM_WAVE_SPEC"]))
            native = read(a.reference / "private-client-outputs.json")
            tokens = [r["output_ids"] for r in native]
            rids = [e["rid"] for e in entries]
            if (
                len(tokens) != 8
                or rids != [r["meta_info"]["id"] for r in native]
                or any(
                    len(t) != 513 or t[0] != e["first"]
                    for t, e in zip(tokens, entries, strict=True)
                )
            ):
                raise ValueError("teacher target differs from TP8 P and frozen B8")
            root = a.out.resolve() / "teacher"
            root.mkdir()
            conf = dict(
                out=str(root),
                probes=probes(),
                arm=a.arm,
                rids=rids,
                lengths=[e["length"] for e in entries],
                tokens=tokens,
                capsule=env["MM_TP8_NATIVE_SHA"],
            )
            path = root / "config.json"
            save(path, conf)
            probe = Path(__file__).resolve().parent / "minimax_teacher_probe"
            env = dict(
                env,
                MM_TEACHER_CONFIG=str(path),
                PYTHONPATH=str(probe) + os.pathsep + env["PYTHONPATH"],
            )
            return service(cmd, env, worker, port)

        def diagnostic_save(path, obj):
            if path.name == "complete.json":
                # Forced sampler outputs cannot establish independent greedy agreement.
                # Never publish a normal completion/timing receipt for this process.
                validate_terminal(path.parent / "teacher")
                path = path.with_name("teacher-complete.json")
                obj = dict(
                    arm=a.arm,
                    capsule=obj["tp8_capsule_sha256"],
                    steps=512,
                    diagnostic_only=True,
                )
            save(path, obj)

        base.service = instrument_service
        base.save = diagnostic_save
        try:
            return base_run(a, runner)
        finally:
            base.service = service
            base.save = save

    steady.run = instrument_run
    steady.main()


def metrics(a, b):
    import torch

    a, b = a.double(), b.double()
    if (
        a.ndim != 2
        or a.shape != b.shape
        or a.shape[1] < 2
        or not (a.isfinite().all() and b.isfinite().all())
    ):
        raise ValueError("incompatible vocabularies or nonfinite logits")
    topa = a.topk(2, -1)
    topb = b.topk(2, -1)
    err = (a - b).abs()
    return [
        dict(
            max_abs=float(err[i].max()),
            rms=float(err[i].square().mean().sqrt()),
            base_top2=topa.indices[i].tolist(),
            candidate_top2=topb.indices[i].tolist(),
            base_margin=float(topa.values[i, 0] - topa.values[i, 1]),
            candidate_margin=float(topb.values[i, 0] - topb.values[i, 1]),
        )
        for i in range(len(a))
    ]


def changed(x, y, lengths, step):
    if x.shape != y.shape or x.ndim != 3 or x.shape[:2] != (60, len(lengths)):
        raise ValueError("sparse selection shape mismatch")
    differences = []
    for layer, sample in (x != y).any(-1).nonzero().tolist():
        bound = math.ceil((lengths[sample] + step) / 128)

        def valid(row):
            return {i for i in row.tolist() if 0 <= i < bound}

        a, b = valid(x[layer, sample]), valid(y[layer, sample])
        differences.append([layer, sample, len(a - b), len(b - a)])
    return differences


def compare(paths, out):
    import torch

    if len({p.resolve() for p in paths}) != 3:
        raise ValueError("use distinct baseline repeat and candidate runs")
    cfg = [read(p / "teacher/config.json") for p in paths]
    for p, c in zip(paths, cfg, strict=True):
        if read(p / "teacher-complete.json") != dict(
            arm=c["arm"], capsule=c["capsule"], steps=512, diagnostic_only=True
        ):
            raise ValueError("missing complete teacher run")
    if [c["arm"] for c in cfg[:2]] != ["A", "A"] or any(
        any(
            c[k] != cfg[0][k]
            for k in ("capsule", "rids", "lengths", "tokens", "probes")
        )
        for c in cfg[1:]
    ):
        raise ValueError("different teacher prefixes, batch or capsule")

    def raw(p, step, rank):
        item = torch.load(
            p / "teacher" / f"{step:03}-raw-{rank}.pt",
            map_location="cpu",
            weights_only=True,
        )
        if (item["step"], item["rank"]) != (step, rank):
            raise ValueError("misaligned evidence")
        return item

    counts = dict(
        repeat_top1_changes=0,
        candidate_top1_changes=0,
        candidate_above_repeat_max_abs=0,
        repeat_changed_sets=0,
        candidate_changed_sets=0,
    )
    with out.open("x") as f:
        for step in cfg[0]["probes"]:
            blocks = []
            for rank in range(8):
                rows = [raw(p, step, rank) for p in paths]
                natural = [
                    read(p / "teacher" / f"{step:03}-natural-{rank}.json")
                    for p in paths
                ]
                if rank == 0:
                    gold = [r["logits"] for r in rows]
                    ab, ac = metrics(gold[0], gold[1]), metrics(gold[0], gold[2])
                    rank0natural = natural
                    rank0_hashes = [
                        (r["logits_sha256"], r["logits_dtype"]) for r in rows
                    ]
                    for i in range(8):
                        for logits, ids in zip(gold, natural, strict=True):
                            if logits[i, ids[i]] != logits[i].max():
                                raise ValueError(
                                    "native greedy sample is not a full-vocabulary argmax"
                                )
                        counts["repeat_top1_changes"] += int(
                            natural[0][i] != natural[1][i]
                        )
                        counts["candidate_top1_changes"] += int(
                            natural[0][i] != natural[2][i]
                        )
                        counts["candidate_above_repeat_max_abs"] += int(
                            ac[i]["max_abs"] > ab[i]["max_abs"]
                        )
                elif [
                    (r["logits_sha256"], r["logits_dtype"]) for r in rows
                ] != rank0_hashes:
                    raise ValueError("TP ranks hold different full vocabulary logits")
                elif natural != rank0natural:
                    raise ValueError("ranks disagree on unforced native token")
                changes = [
                    changed(rows[0]["blocks"], r["blocks"], cfg[0]["lengths"], step)
                    for r in rows[1:]
                ]
                for k, ds in zip(
                    ("repeat_changed_sets", "candidate_changed_sets"), changes
                ):
                    counts[k] += sum(bool(m or n) for _, _, m, n in ds)
                if any(changes):
                    blocks.append(
                        dict(rank=rank, repeat=changes[0], candidate=changes[1])
                    )
            f.write(
                json.dumps(
                    dict(
                        step=step,
                        repeat=ab,
                        candidate=ac,
                        native_top1=rank0natural,
                        changed_sparse_rows=blocks,
                    )
                )
                + "\n"
            )
        f.write(json.dumps(dict(summary=counts)) + "\n")
    return counts


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["compare"]:
        p = argparse.ArgumentParser()
        for k in ("baseline", "repeat", "candidate", "out"):
            p.add_argument("--" + k, type=Path, required=True)
        args = p.parse_args(sys.argv[2:])
        print(
            json.dumps(compare((args.baseline, args.repeat, args.candidate), args.out))
        )
    else:
        setup()
