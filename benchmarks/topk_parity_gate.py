"""Offline teacher-forced logical Top-K and consumption qualification."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmarks.logit_parity_gate import Row, SHA256, compare as compare_logits


STAGES = ("index_selected", "attention_consumed")
ISSUE_NAMES = (
    "illegal_ids", "duplicate_ids", "non_padding_after_padding",
    "empty_selection_rows", "wrong_valid_count_rows",
)


def _key(row):
    sample, request, step = (row[field] for field in ("sample", "request", "step"))
    if (
        type(sample) is not str or not sample or type(request) is not str or not request
        or type(step) is not int or step < 0
    ):
        raise ValueError("invalid teacher position key")
    return sample, request, step


def _visible_units(stage, length):
    size = stage["block_size"] if stage["unit"] == "block" else 1
    return (length + size - 1) // size


def _contract(plan):
    if set(plan["stages"]) != set(STAGES):
        raise ValueError("both selection and consumption stages are required")
    contracts = {}
    for name in STAGES:
        stage = plan["stages"][name]
        layers, tp = stage["layers"], plan["tp"]
        if (
            type(tp) is not int or tp <= 0 or stage["unit"] not in ("block", "token")
            or type(stage["block_size"]) is not int or stage["block_size"] <= 0
            or type(stage["width"]) is not int or stage["width"] <= 0
            or type(stage["padding_id"]) is not int or stage["padding_id"] >= 0
            or not isinstance(layers, dict) or not layers
        ):
            raise ValueError("invalid stage geometry")
        coordinates = {}
        for layer_id, rank_heads in layers.items():
            if not layer_id.isascii() or not layer_id.isdecimal() or str(int(layer_id)) != layer_id:
                raise ValueError("invalid layer ID")
            if set(rank_heads) != {str(rank) for rank in range(tp)}:
                raise ValueError("incomplete rank/head map")
            for rank, head_map in rank_heads.items():
                if not isinstance(head_map, list) or not head_map or any(
                    type(head) is not int or head < 0 for head in head_map
                ) or len(set(head_map)) != len(head_map):
                    raise ValueError("invalid local/global head map")
                for local_head, global_head in enumerate(head_map):
                    coordinates[(name, int(layer_id), int(rank), local_head)] = global_head
        contracts.update(coordinates)
    return contracts


def _plan_rows(rows, stages):
    expected = {}
    for row in rows:
        key = _key(row)
        digest = row["prefix_sha256"]
        length = row["visible_tokens"]
        if (
            key in expected
            or not isinstance(digest, str) or not SHA256.fullmatch(digest)
            or type(length) is not int or length <= 0
        ):
            raise ValueError("invalid or duplicate teacher position")
        overrides = row.get("expected_valid_counts", {})
        if not isinstance(overrides, dict) or set(overrides) - set(STAGES):
            raise ValueError("invalid expected Top-K count stages")
        counts = {}
        for name, stage in stages.items():
            maximum = min(stage["width"], _visible_units(stage, length))
            count = overrides.get(name, maximum)
            if type(count) is not int or not 1 <= count <= maximum:
                raise ValueError("invalid expected Top-K valid count")
            counts[name] = count
        expected[key] = (digest, length, counts)
    if not expected:
        raise ValueError("empty Top-K plan")
    return expected


def _capture(rows, expected, contracts, stages):
    samples = {}
    issues = {stage: Counter() for stage in STAGES}
    for row in rows:
        position = _key(row)
        if position not in expected or row["prefix_sha256"] != expected[position][0]:
            raise ValueError("unexpected teacher position or consumed-prefix digest")
        coordinate = tuple(row[field] for field in ("stage", "layer", "rank", "local_head"))
        if (
            any(type(item) is not int for item in (*coordinate[1:], row["global_head"]))
            or coordinate not in contracts or row["global_head"] != contracts[coordinate]
        ):
            raise ValueError("unexpected stage/layer/rank/head mapping")
        key = (position, coordinate)
        if key in samples:
            raise ValueError("duplicate Top-K observation")
        ids = row["logical_ids"]
        stage_name = coordinate[0]
        stage = stages[stage_name]
        if not isinstance(ids, list) or len(ids) != stage["width"]:
            raise ValueError("unexpected Top-K width")
        _, token_length, counts = expected[position]
        upper = _visible_units(stage, token_length)
        valid = []
        padding = False
        for index in ids:
            if type(index) is not int:
                issues[coordinate[0]]["illegal_ids"] += 1
            elif index == stage["padding_id"]:
                padding = True
            elif 0 <= index < upper:
                issues[coordinate[0]]["non_padding_after_padding"] += int(padding)
                valid.append(index)
            else:
                issues[coordinate[0]]["illegal_ids"] += 1
        issues[coordinate[0]]["duplicate_ids"] += len(valid) - len(set(valid))
        issues[coordinate[0]]["empty_selection_rows"] += not valid
        issues[stage_name]["wrong_valid_count_rows"] += len(valid) != counts[stage_name]
        samples[key] = tuple(valid)
    if len(samples) != len(expected) * len(contracts):
        raise ValueError("incomplete Top-K coverage")
    return samples, issues


def compare(reference, candidate, *, plan):
    """Compare ordered valid logical IDs. Top-K differences always fail."""
    contracts = _contract(plan)
    expected = _plan_rows(plan["rows"], plan["stages"])
    left, left_issues = _capture(reference, expected, contracts, plan["stages"])
    right, right_issues = _capture(candidate, expected, contracts, plan["stages"])
    reports = {}
    for stage_name in STAGES:
        jaccards = []
        counts = Counter()
        for key, a in left.items():
            if key[1][0] != stage_name:
                continue
            b = right[key]
            a_set, b_set = set(a), set(b)
            union = a_set | b_set
            difference = len(a_set ^ b_set)
            jaccards.append(1 - difference / len(union) if union else 1.0)
            counts["ordered_mismatch_rows"] += a != b
            counts["set_mismatch_rows"] += difference != 0
            counts["order_only_rows"] += a != b and not difference and sorted(a) == sorted(b)
            counts["symmetric_difference_total"] += difference
            counts["symmetric_difference_max"] = max(counts["symmetric_difference_max"], difference)
        reports[stage_name] = {
            **counts, "rows": len(jaccards),
            "min_jaccard": min(jaccards), "median_jaccard": median(jaccards),
            "reference_issues": {name: left_issues[stage_name][name] for name in ISSUE_NAMES},
            "candidate_issues": {name: right_issues[stage_name][name] for name in ISSUE_NAMES},
        }
    passed = all(
        report["ordered_mismatch_rows"] == 0
        and not any(report["reference_issues"].values())
        and not any(report["candidate_issues"].values())
        for report in reports.values()
    )
    return {"schema": "topk-parity-gate-v1", "passes_topk_gate": passed, "stages": reports}


def qualify(reference_logits, candidate_logits, reference_topk, candidate_topk,
            *, plan, require_bitwise=False):
    """Run both gates against one frozen plan, with no partial pass."""
    _contract(plan)
    expected = {key: digest for key, (digest, _, _) in
                _plan_rows(plan["rows"], plan["stages"]).items()}
    logits = compare_logits(reference_logits, candidate_logits, expected=expected,
                            vocab_size=plan["vocab_size"], tp=plan["tp"],
                            require_bitwise=require_bitwise)
    topk = compare(reference_topk, candidate_topk, plan=plan)
    return {
        "schema": "teacher-parity-qualification-v1",
        "passes_teacher_parity": logits["passes_logit_gate"] and topk["passes_topk_gate"],
        "logits": logits,
        "topk": topk,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--logits", type=Path, nargs=2, metavar=("REFERENCE_JSONL", "CANDIDATE_JSONL"))
    parser.add_argument("--require-bitwise", action="store_true")
    args = parser.parse_args()
    if args.require_bitwise and not args.logits:
        parser.error("--require-bitwise requires --logits")
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    with ExitStack() as stack:
        def read(path):
            return map(json.loads, stack.enter_context(path.open(encoding="utf-8")))

        reference, candidate = read(args.reference), read(args.candidate)
        if args.logits:
            left, right = (map(lambda row: Row(**row), read(path)) for path in args.logits)
            result = qualify(left, right, reference, candidate, plan=plan,
                             require_bitwise=args.require_bitwise)
            passed = result["passes_teacher_parity"]
        else:
            result = compare(reference, candidate, plan=plan)
            passed = result["passes_topk_gate"]
    result["plan_sha256"] = sha256(plan_bytes).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
