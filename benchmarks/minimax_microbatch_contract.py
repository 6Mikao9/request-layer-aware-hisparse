"""CPU validation for experimental MiniMax split-attention dispatch receipts."""

from collections.abc import Mapping

from benchmarks.topk_parity_gate import qualify


def validate_dispatch(ordered_requests, receipts, *, tp, steps, split_at, collectives):
    """Validate a fixed request partition, Graph scope and TP collective trace.

    The first candidate splits sparse selector/swap/attention only, rejoining
    in original order before the unchanged full-batch TP and MoE stages.
    `collectives` is the frozen ordered list of actual (layer, kind, shape)
    signatures from a corresponding unsplit capture. Capture tools must
    observe execution, not copy the planned values to raise coverage.
    """
    requests = tuple(ordered_requests)
    steps = tuple(steps)
    if (type(tp) is not int or tp not in (4, 8)
            or type(split_at) is not int or not 0 < split_at < len(requests)
            or any(type(req) is not str or not req for req in requests)
            or len(set(requests)) != len(requests)
            or not steps or any(type(step) is not int or step <= 0 for step in steps)
            or sorted(set(steps)) != list(steps)
            or not collectives):
        raise ValueError("invalid frozen split-attention plan")
    partitions = (requests[:split_at], requests[split_at:])
    seen = set()
    rank_slots = {}
    for row in receipts:
        rank, step = row["rank"], row["step"]
        key = rank, step
        if (type(rank) is not int or not 0 <= rank < tp
                or type(step) is not int or step not in steps or key in seen):
            raise ValueError("unexpected or duplicate rank and decode step")
        seen.add(key)
        if type(row["actual_batch"]) is not int or row["actual_batch"] != len(requests):
            raise ValueError("actual full batch changed")
        if (row["graph_replayed"] is not True or type(row["graph_bucket"]) is not int
                or row["graph_bucket"] != len(requests)):
            raise ValueError("split-attention dispatch is not the planned full-batch Graph replay")
        if tuple(row["rejoined_requests"]) != requests:
            raise ValueError("microbatch output was not restored in the original order")
        if row["collectives"] != collectives:
            raise ValueError("full-batch TP collective order, shape or coverage changed")
        parts = row["partitions"]
        if len(parts) != 2:
            raise ValueError("expected exactly two executed microbatches")
        slots = set()
        ordered_slots = []
        for part, expected in zip(parts, partitions, strict=True):
            if tuple(part["requests"]) != expected or len(part["req_slots"]) != len(expected):
                raise ValueError("executed microbatch request mapping differs")
            for slot in part["req_slots"]:
                if type(slot) is not int or slot < 0 or slot in slots:
                    raise ValueError("invalid or overlapping active request-slot ownership")
                slots.add(slot)
                ordered_slots.append(slot)
        if rank_slots.setdefault(rank, ordered_slots) != ordered_slots:
            raise ValueError("request-slot ownership changed inside the fixed replay window")
    if len(seen) != tp * len(steps):
        raise ValueError("incomplete split-attention rank and decode-step coverage")
    return {"passes_dispatch_contract": True, "batch": len(requests),
            "split_sizes": [len(part) for part in partitions], "rank_steps": len(seen)}


def qualify_split(reference_logits, candidate_logits, reference_topk, candidate_topk,
                  *, teacher_plan, ordered_requests, split_at, dispatch, collectives):
    """Require observed dispatch coverage and bitwise teacher-forced parity."""
    ordered_requests = tuple(ordered_requests)
    requested = set(ordered_requests)
    teacher_rows = teacher_plan["rows"]
    if any(not isinstance(row, Mapping) for row in teacher_rows):
        raise ValueError("invalid split-attention teacher plan")
    layers = {str(layer) for layer in range(60)}
    if any(set(stage["layers"]) != layers for stage in teacher_plan["stages"].values()):
        raise ValueError("split-attention parity requires all 60 MiniMax sparse layers")
    steps = sorted({row["step"] for row in teacher_rows})
    if any({row["request"] for row in teacher_rows if row["step"] == step} != requested
           for step in steps):
        raise ValueError("teacher plan does not cover the full split batch at each step")
    shape = validate_dispatch(ordered_requests, dispatch, tp=teacher_plan["tp"], steps=steps,
                              split_at=split_at, collectives=collectives)
    scores = qualify(reference_logits, candidate_logits, reference_topk, candidate_topk,
                     plan=teacher_plan, require_bitwise=True)
    return {"schema": "minimax-split-attention-qualification-v1",
            "passes_split_attention_gate": scores["passes_teacher_parity"],
            "dispatch": shape, "teacher": scores}
