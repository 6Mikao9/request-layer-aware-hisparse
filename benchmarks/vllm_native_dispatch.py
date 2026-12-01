"""Evidence for a staged cohort measured under native variable-B scheduling."""

from collections import Counter
from hashlib import sha256
import json


SCHEMA = "native-variable-b-v1"
OUTPUTS = 512


def request_key(rid):
    return sha256(rid.encode()).hexdigest()[:20]


class NativeDecodeGraph:
    """Buffer rank metadata in memory and write once at completion."""

    def __init__(self, batch):
        self.batch = batch
        self.startup = 0
        self.progress = Counter()
        self.request_keys = {}
        self.rows = []

    def observe(self, progress, counts, buckets, readbacks):
        ids = set(progress)
        if not self.rows and ids and not ids.intersection(readbacks):
            self.startup += 1
            return False
        if (len(readbacks) != self.batch or not ids or ids - set(readbacks)
                or counts != [1] * len(ids)):
            raise ValueError("native decode contains foreign, unverified or non-unit work")
        if not self.request_keys:
            self.request_keys = {rid: request_key(rid) for rid in readbacks}
        steps = {}
        for rid, computed in progress.items():
            ordinal = int(computed) - readbacks[rid] + 1
            if ordinal != self.progress[rid] + 1 or ordinal > OUTPUTS:
                raise ValueError("native decode did not advance from the verified boundary")
            self.progress[rid] = ordinal
            steps[self.request_keys[rid]] = ordinal
        self.rows.append(dict(progress=steps, buckets=buckets))
        return len(self.progress) == self.batch and all(n == OUTPUTS for n in self.progress.values())

    def receipt(self, rank):
        return dict(schema=SCHEMA, rank=rank, startup_steps_excluded=self.startup, steps=self.rows)


def validate_dispatch(events, batch):
    """Return actual nonempty schedules and aggregate CPU dispatch evidence."""
    dispatches = [event for event in events if event["event"] == "native_decode_dispatch"]
    terminals = [event for event in events if event["event"] == "trace_complete"]
    if len(terminals) != 1 or events[-1] is not terminals[0]:
        raise ValueError("missing native dispatch terminal record")
    terminal = terminals[0]
    if (terminal.get("dispatch_schema") != SCHEMA or terminal.get("dispatch_rounds") != len(dispatches)
            or terminal.get("scheduled_d_tokens") != batch * OUTPUTS
            or terminal.get("per_request_d_tokens") != OUTPUTS):
        raise ValueError("native dispatch terminal differs from fixed wave")
    ordinals = Counter()
    batch_counts = Counter()
    executed = []
    previous_end = None
    first_start = None
    empty_schedule_ns = 0
    spill_pending_rounds = 0
    for index, row in enumerate(dispatches, 1):
        start, end = row["start_ns"], row["end_ns"]
        before, after = row["pending_before"], row["pending_after"]
        if (row["round"] != index or type(start) is not int or type(end) is not int
                or start < (previous_end if previous_end is not None else 0) or end < start
                or type(before) is not bool or type(after) is not bool):
            raise ValueError("invalid native dispatch timing or spill state")
        if first_start is None:
            first_start = start
        previous_end = end
        progress = {}
        for request, ordinal in row["progress"]:
            if (type(request) is not int or not 1 <= request <= batch or request in progress
                    or type(ordinal) is not int or ordinal != ordinals[request] + 1 or ordinal > OUTPUTS):
                raise ValueError("invalid native scheduler request progression")
            ordinals[request] = ordinal
            progress[request] = ordinal
        batch_counts[len(progress)] += 1
        spill_pending_rounds += int(before or after)
        if progress:
            executed.append(progress)
        else:
            empty_schedule_ns += end - start
    if (len(ordinals) != batch or set(ordinals.values()) != {OUTPUTS}
            or terminal["scheduled_decode_ordinals"] != len(executed)):
        raise ValueError("incomplete native per-request dispatch")
    return executed, dict(
        schema=SCHEMA, scheduler_rounds=len(dispatches), actual_b_histogram=dict(sorted(batch_counts.items())),
        spill_pending_rounds=spill_pending_rounds, empty_round_schedule_ns=empty_schedule_ns,
        scheduler_trace_span_ns=previous_end - first_start,
        scheduled_d_tokens=batch * OUTPUTS, per_request_d_tokens=OUTPUTS,
    )


def read_rank_graph(root, rank, request_ordinals, expected):
    """Validate worker execution against every nonempty scheduler dispatch."""
    data = json.loads((root / f"native-decode-{rank}.json").read_bytes())
    if (data["schema"] != SCHEMA or data["rank"] != rank
            or type(data["startup_steps_excluded"]) is not int or data["startup_steps_excluded"] < 0
            or len(data["steps"]) != len(expected)):
        raise ValueError("incomplete native rank graph evidence")
    execution = Counter()
    for row, scheduled in zip(data["steps"], expected):
        progress = {request_ordinals[key]: ordinal for key, ordinal in row["progress"].items()}
        buckets = row["buckets"]
        if (progress != scheduled or not isinstance(buckets, list) or len(buckets) > 1
                or any(type(bucket) is not int or bucket < len(progress) for bucket in buckets)):
            raise ValueError("native worker graph differs from scheduler dispatch")
        execution[(len(progress), buckets[0] if buckets else None)] += 1
    counts = [
        dict(actual_b=batch, graph_bucket=bucket, steps=steps)
        for (batch, bucket), steps in sorted(execution.items(), key=lambda item: (item[0][0], item[0][1] or 0))
    ]
    return dict(rank=rank, startup_steps_excluded=data["startup_steps_excluded"], execution=counts)
