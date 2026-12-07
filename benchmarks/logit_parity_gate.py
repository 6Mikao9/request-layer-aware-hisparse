"""Offline qualification for complete, pre-sampling teacher-forced logits."""

import argparse
from array import array
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re


MAX_ABS_LOGIT_ERROR = 1e-3
ERROR_BOUNDS = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, MAX_ABS_LOGIT_ERROR)
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Row:
    sample: str
    request: str
    step: int
    prefix_sha256: str
    rank: int
    vocab_start: int
    scores: list


def _rows(rows, expected, tp, vocab_size):
    grouped = {}
    for row in rows:
        if (
            type(row.sample) is not str or not row.sample
            or type(row.request) is not str or not row.request
            or type(row.step) is not int or row.step < 0
        ):
            raise ValueError("invalid teacher row key")
        key = (row.sample, row.request, row.step)
        if key not in expected or row.prefix_sha256 != expected[key]:
            raise ValueError("unexpected teacher row or consumed-prefix digest")
        if type(row.rank) is not int or not 0 <= row.rank < tp:
            raise ValueError("invalid TP rank")
        if type(row.vocab_start) is not int or row.vocab_start < 0 or not row.scores:
            raise ValueError("invalid vocabulary range")
        try:
            scores = array("f", row.scores)
        except (TypeError, OverflowError) as exc:
            raise ValueError("invalid float32 logits") from exc
        if not all(map(math.isfinite, scores)):
            raise ValueError("nonfinite float32 logits")
        ranks = grouped.setdefault(key, {})
        if row.rank in ranks:
            raise ValueError("duplicate rank for teacher row")
        ranks[row.rank] = (row.vocab_start, scores)
    if grouped.keys() != expected.keys():
        raise ValueError("missing teacher rows")

    for key, ranks in grouped.items():
        if len(ranks) != tp:
            raise ValueError("missing TP rank for teacher row")
        shards = sorted(ranks.values(), key=lambda item: item[0])
        _, first = shards[0]
        if all(start == 0 and len(values) == vocab_size for start, values in shards):
            if any(values.tobytes() != first.tobytes() for _, values in shards[1:]):
                raise ValueError("replicated full-vocabulary TP logits differ")
            grouped[key] = first
            continue
        merged = array("f")
        for start, values in shards:
            if start != len(merged):
                raise ValueError("TP vocabulary gap or overlap")
            merged.extend(values)
        if len(merged) != vocab_size:
            raise ValueError("incomplete or padded vocabulary")
        grouped[key] = merged
    return grouped


def compare(reference, candidate, *, expected, vocab_size, tp, require_bitwise=False):
    """Qualify one explicit teacher plan with pre-sampling float32 logits.

    The caller supplies the exact set of (sample, request, step) keys and
    canonical consumed-prefix SHA-256 digests from a frozen plan. The compared
    vectors must use the same model-vocabulary token IDs and exclude padding.
    """
    if type(tp) is not int or tp <= 0 or type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("invalid TP size or vocabulary size")
    if not expected or any(
        not isinstance(key, tuple) or len(key) != 3
        or any(not isinstance(item, str) or not item for item in key[:2])
        or type(key[2]) is not int or key[2] < 0
        or not isinstance(digest, str) or not SHA256.fullmatch(digest)
        for key, digest in expected.items()
    ):
        raise ValueError("invalid or empty teacher plan")

    left = _rows(reference, expected, tp, vocab_size)
    right = _rows(candidate, expected, tp, vocab_size)
    bins = Counter()
    max_error = 0.0
    failing_rows = argmax_mismatches = bitwise_mismatches = 0
    abs_sum = 0.0
    for key, a in left.items():
        b = right[key]
        bitwise_mismatches += a.tobytes() != b.tobytes()
        argmax_mismatches += a.index(max(a)) != b.index(max(b))
        row_max = 0.0
        for x, y in zip(a, b, strict=True):
            delta = abs(x - y)
            abs_sum += delta
            row_max = max(row_max, delta)
            bins[bisect_left(ERROR_BOUNDS, delta)] += 1
        max_error = max(max_error, row_max)
        failing_rows += row_max > MAX_ABS_LOGIT_ERROR

    count = len(expected) * vocab_size
    passed = not (failing_rows or argmax_mismatches or (require_bitwise and bitwise_mismatches))
    return {
        "schema": "logit-parity-gate-v1",
        "passes_logit_gate": passed,
        "required_max_abs_error": MAX_ABS_LOGIT_ERROR,
        "required_float32_bitwise": require_bitwise,
        "max_abs_error": max_error,
        "mean_abs_error": abs_sum / count,
        "abs_error_histogram_upper_inclusive": [*ERROR_BOUNDS, None],
        "abs_error_histogram_counts": [bins[index] for index in range(len(ERROR_BOUNDS) + 1)],
        "rows_exceeding_threshold": failing_rows,
        "argmax_mismatch_rows": argmax_mismatches,
        "float32_bitwise_mismatch_rows": bitwise_mismatches,
        "teacher_rows": len(expected),
        "vocab_size": vocab_size,
        "compared_values": count,
        "tp_ranks_per_arm": tp,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="JSON object with tp, vocab_size and rows")
    parser.add_argument("reference", type=Path, help="private JSONL with one Row per TP rank")
    parser.add_argument("candidate", type=Path, help="private JSONL with one Row per TP rank")
    parser.add_argument("--require-bitwise", action="store_true")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    expected = {}
    for row in plan["rows"]:
        key = (row["sample"], row["request"], row["step"])
        if key in expected:
            raise ValueError("duplicate teacher plan row")
        expected[key] = row["prefix_sha256"]
    with args.reference.open(encoding="utf-8") as reference, args.candidate.open(encoding="utf-8") as candidate:
        result = compare(
            (Row(**json.loads(line)) for line in reference),
            (Row(**json.loads(line)) for line in candidate),
            expected=expected, vocab_size=plan["vocab_size"], tp=plan["tp"],
            require_bitwise=args.require_bitwise,
        )
    result["teacher_plan_sha256"] = sha256(plan_bytes).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["passes_logit_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
