"""Compare private MiniMax previous-token GPU KV journals at matched prefixes."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

from benchmarks import minimax_tp4_teacher as teacher
from benchmarks.minimax_kv_tail_proof import LAYERS, source_shape, validate_source_journal

COUNT_FIELDS = ("differing_bytes", "changed_request_rows", "baseline_nonfinite", "candidate_nonfinite",
                "nonfinite_mask_mismatches", "finite_pairs")


def _check_runs(roots):
    if roots[0].resolve() == roots[1].resolve():
        raise ValueError("compare distinct completed teacher runs")
    configs = [teacher.read(root / "teacher/config.json") for root in roots]
    left, right = configs
    tp, batch, steps = teacher.validate_tp(left), teacher.validate_batch(left), teacher.forced_steps(left)
    if (teacher.validate_tp(right) != tp or teacher.validate_batch(right) != batch
            or teacher.forced_steps(right) != steps
            or any(cfg["arm"] not in ("B", "D") or teacher.validate_proof_modes(cfg) != (True, True) for cfg in configs)
            or any(left[key] != right[key] for key in ("identity", "rids", "lengths", "input_sha", "tokens", "probes",
                                                       "projection", "reference_config"))
            or any(left.get(key) != right.get(key) for key in ("tp8_capsule_sha256", "teacher_source_arm"))
            or (tp == 4 and left.get("tp8_capsule_sha256") is not None)
            or any(len(tokens) != steps + 1 for tokens in left["tokens"])):
        raise ValueError("KV journals differ in same-prefix teacher identity or proof scope")
    execution = teacher.verify_execution(roots, configs, native_repeat=(left["arm"], right["arm"]) == ("B", "B"))
    for cfg, root in zip(configs, roots, strict=True):
        captured = teacher.read(root / "teacher-complete.json")
        expected = teacher.terminal(cfg | {"out": str(root / "teacher")}, captured)
        if captured != expected:
            raise ValueError("invalid complete teacher receipt for source journal")
    worker = left["execution"].get("worker_sha256")
    if not isinstance(worker, str) or re.fullmatch(r"[a-f0-9]{64}", worker) is None:
        raise ValueError("source journal requires an attested worker source SHA-256")
    return configs, tp, batch, steps, execution["status"]


def _measures(left, right, shape):
    a = np.frombuffer(left, dtype="<u2").reshape(shape)
    bad_a = (a & 0x7f80) == 0x7f80
    reduce_dims = (0, 3, 4)
    if left == right:
        zeros = np.zeros(shape[1:3], dtype=np.int64)
        nonfinite = bad_a.sum(axis=reduce_dims)
        return dict(differing_bytes=zeros, changed_request_rows=zeros, baseline_nonfinite=nonfinite,
                    candidate_nonfinite=nonfinite, nonfinite_mask_mismatches=zeros,
                    finite_pairs=(~bad_a).sum(axis=reduce_dims), max_abs=zeros, sse=zeros)
    byte_shape = (*shape[:-1], 2 * shape[-1])
    differing_bytes = (np.frombuffer(left, np.uint8).reshape(byte_shape)
                       != np.frombuffer(right, np.uint8).reshape(byte_shape)).sum(axis=reduce_dims)
    b = np.frombuffer(right, dtype="<u2").reshape(shape)
    bad_b = (b & 0x7f80) == 0x7f80
    finite = ~(bad_a | bad_b)
    diff = np.zeros(shape, dtype=np.float64)
    f32_a = (a.astype(np.uint32) << 16).view(np.float32)
    f32_b = (b.astype(np.uint32) << 16).view(np.float32)
    np.subtract(f32_a, f32_b, out=diff, where=finite, dtype=np.float64)
    return dict(differing_bytes=differing_bytes, changed_request_rows=differing_bytes > 0,
                baseline_nonfinite=bad_a.sum(axis=reduce_dims), candidate_nonfinite=bad_b.sum(axis=reduce_dims),
                nonfinite_mask_mismatches=(bad_a != bad_b).sum(axis=reduce_dims), finite_pairs=finite.sum(axis=reduce_dims),
                max_abs=np.abs(diff).max(axis=reduce_dims), sse=np.square(diff).sum(axis=reduce_dims))


def _empty_stats(count):
    return {name: np.zeros(count, dtype=np.int64) for name in COUNT_FIELDS} | {
        "max_abs": np.zeros(count, dtype=np.float64), "sse": np.zeros(count, dtype=np.float64),
    }


def _reduce(stats, step, step_totals, rank_layer_totals):
    index = step - 2
    for key in (*COUNT_FIELDS, "sse"):
        step_totals[key][index] += stats[key].sum()
        rank_layer_totals[key] += stats[key].sum(axis=1)
    step_totals["max_abs"][index] = max(step_totals["max_abs"][index], stats["max_abs"].max())
    np.maximum(rank_layer_totals["max_abs"], stats["max_abs"].max(axis=1), out=rank_layer_totals["max_abs"])


def _summary(stats, index):
    counts = {name: int(stats[name][index]) for name in COUNT_FIELDS}
    pairs = counts["finite_pairs"]
    return counts | dict(max_abs=float(stats["max_abs"][index]) if pairs else None,
                         rms=float(np.sqrt(stats["sse"][index] / pairs)) if pairs else None)


def compare(baseline, candidate):
    roots = (Path(baseline), Path(candidate))
    configs, tp, batch, steps, budget_status = _check_runs(roots)
    shape = source_shape(batch)
    step_totals, layer_totals = _empty_stats(steps - 1), _empty_stats(LAYERS)
    earliest, rank_reports = None, []
    for rank in range(tp):
        rank_layer_totals = _empty_stats(LAYERS)
        journals = [validate_source_journal(root / "teacher", rank, cfg | {"probes": range(2, steps + 1)}, steps)
                    for root, cfg in zip(roots, configs, strict=True)]
        left_path, right_path = [root / "teacher" / f"tail-sources-{rank}.bin" for root in roots]
        with left_path.open("rb") as left, right_path.open("rb") as right:
            for step in range(2, steps + 1):
                payloads = []
                for journal, stream in zip(journals, (left, right), strict=True):
                    meta = journal[step]
                    payload = stream.read(meta["nbytes"])
                    if len(payload) != meta["nbytes"] or sha256(payload).hexdigest() != meta["sha256"]:
                        raise ValueError(f"KV tail source journal changed after validation for rank {rank} at D{step}")
                    payloads.append(payload)
                stats = _measures(*payloads, shape)
                _reduce(stats, step, step_totals, rank_layer_totals)
                changed = np.argwhere(stats["changed_request_rows"])
                if changed.size:
                    layer, row = map(int, changed[0])
                    coordinates = (step, layer, rank, row)
                    if earliest is None or coordinates < earliest[0]:
                        earliest = coordinates, _summary(stats, (layer, row))
            if left.read(1) or right.read(1):
                raise ValueError(f"KV tail source journal has trailing data for rank {rank}")
        for name in (*COUNT_FIELDS, "sse"):
            layer_totals[name] += rank_layer_totals[name]
        np.maximum(layer_totals["max_abs"], rank_layer_totals["max_abs"], out=layer_totals["max_abs"])
        rank_reports.append(dict(rank=rank, layers=[dict(layer=layer, **_summary(rank_layer_totals, layer))
                                                   for layer in range(LAYERS)]))

    first = None
    if earliest is not None:
        (step, layer, rank, row), metrics = earliest
        first = dict(snapshot_d=step, generated_d=step - 1, layer=layer, rank=rank,
                     packed_request_index=row, **metrics)
    return dict(schema="minimax-kv-tail-source-comparison-v1", timing_qualified=False,
                comparison_scope="matched-prefix previous-token GPU K/V source, both placements",
                error_norm_scope="finite BF16 pairs, FP64 differences",
                request_index_base=0, tp_size=tp, batch=batch, layers=LAYERS, compared_steps=steps - 1,
                arms=[cfg["arm"] for cfg in configs], budget_attestation=budget_status,
                earliest_byte_mismatch=first,
                by_snapshot=[dict(snapshot_d=step, generated_d=step - 1, **_summary(step_totals, step - 2))
                             for step in range(2, steps + 1)],
                by_layer=[dict(layer=layer, **_summary(layer_totals, layer)) for layer in range(LAYERS)],
                by_rank_layer=rank_reports)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
