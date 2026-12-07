"""Recompute aggregate-only metrics for completed MiniMax SGLang A/B/D/E runs."""

import argparse
import itertools
import json
import re
from pathlib import Path

from benchmarks.minimax_pd_steady import collect, wave_identity
from benchmarks.minimax_residency_boundary import DECODE, MEASURED, WARM, classify
from benchmarks.pd_client_cadence import summarize
from benchmarks.summarize_minimax_sgl_boundary import digest, public_state, read, window_evidence


CAPACITY = ("page_size", "profiled_physical_main_rows", "main_physical_bytes", "main_mapped_bytes",
            "logical_capacity_rows", "logical_main_payload_bytes", "active_hot_rows",
            "active_logical_rows", "active_level", "index_device_bytes", "host_capacity_rows",
            "host_main_bytes", "effective_host_ratio")


def _capacity(rows):
    result = []
    for row in rows:
        free = row.get("shared_unmapped_physical_bytes", 0)
        total = row["main_physical_bytes"] + row["index_device_bytes"] + free
        if free < 0 or row.get("device_main_and_index_bytes", total) != total:
            raise ValueError("inconsistent main/index physical budget")
        result.append(dict({key: row[key] for key in CAPACITY},
                           **{key: row[key] for key in ("physical_pool_scope", "index_virtual_capacity_bytes",
                                                       "shared_unmapped_physical_bytes") if key in row},
                           device_main_and_index_bytes=total))
    return result


def _projection_request(record):
    backend = record.get("requested_projection_backend", "bf16")
    extension = record.get("marlin_extension_sha256")
    if backend not in ("bf16", "marlin") or (
        backend == "marlin"
        and (not isinstance(extension, str) or not re.fullmatch("[a-f0-9]{64}", extension))
    ) or (backend == "bf16" and extension is not None):
        raise ValueError("invalid requested projection provenance")
    return backend, extension


def _placement(arm, ranks, wave, tp):
    if arm == "A":
        return {"scope": "resident native D; host buffer absent"}
    if arm == "B":
        return {"scope": "native HiSparse; per-step placement not captured"}
    if any(not row.get("transition_trace") for row in ranks):
        return {"scope": "per-step placement not captured"}
    ready = classify(dict(arm=arm, tp=tp, batch=len(wave), status="completed",
                          series_sha256="0"*64, input_sha256=[entry["input_sha"] for entry in wave],
                          ranks=[dict(row, import_readbacks=len(wave)) for row in ranks]),
                     supported_tp=(4, 8))
    first = ranks[0]
    fields = ("import_state", "transition_trace", "fill_changes")
    if ready["placement"] == "unknown" or any(
        any(row.get(key) != first.get(key) for key in fields) for row in ranks[1:]
    ):
        return {"scope": "rank residency evidence incomplete or inconsistent"}
    trace = first["transition_trace"]
    return dict(ready, scope="all-rank committed GPU layer modes",
                import_state=public_state(first["import_state"]),
                first_decode_state=public_state(trace["first_decode"]),
                committed_changes=list(map(public_state, trace["committed"])),
                complete_through=trace["complete_through"],
                measured_window=window_evidence(first))


def read_run(root):
    filenames = [name for name in ("complete.json", "performance-complete.json")
                 if (root / name).is_file()]
    if len(filenames) != 1:
        raise ValueError("expected exactly one completed SGLang summary")
    summary = read(root / filenames[0])
    plan, wave = read(root / "plan.json"), read(root / "wave.json")
    backend, extension = _projection_request(plan)
    if (backend, extension) != _projection_request(summary):
        raise ValueError("requested projection differs between launch plan and completed summary")
    arm, tp, batch = plan["arm"], plan["tp_size"], plan["batch"]
    if (arm not in ("A", "B", "D", "E") or tp not in (4, 8) or batch != len(wave)
            or (plan["warm"], plan["steps"], plan["decode_outputs"]) != (WARM, MEASURED, DECODE)
            or not plan["stream"] or summary["profile_range"] is not None
            or summary.get("client_outputs_verified") is not True
            or wave_identity(wave, tp) != plan["identity"]
            or any(summary[key] != plan[key] for key in ("identity", "arm", "tp_size", "batch", "steps"))
            or any(not re.fullmatch("[a-f0-9]{64}", row["input_sha"])
                   or not re.fullmatch("b1-import-[a-f0-9]{16}", row["rid"])
                   or type(row["length"]) is not int or row["length"] < 1 for row in wave)):
        raise ValueError("expected a verified clean D32–D288 steady run")
    evidence = collect(root / "events", wave, MEASURED, arm,
                       summary.get("tp8_capsule_sha256"), tp_size=tp)
    for key in ("outputs", "capacity_at_release", "capacity_at_end", "profile_range", "rank_clocks_ms"):
        if evidence[key] != summary[key]:
            raise ValueError("completed summary differs from the rank readback evidence")
    ranks = [read(root / "events" / f"steady-rank-{rank}.json") for rank in range(tp)]
    events = read(root / "private-client-events.json")
    if set(events) != {row["rid"] for row in wave} or any(
        not rows or rows[-1][0] != DECODE
        or any(type(ns) is not int or ns < 0 for _, ns in rows) for rows in events.values()
    ):
        raise ValueError("private SSE events differ from the completed wave")
    cadence = summarize(events, WARM, MEASURED)
    cadence.pop("frontier_ns")
    seconds = cadence["whole_window_seconds"]
    cadence["whole_window_wave_tpot_ms"] = seconds * 1000 / MEASURED if seconds else None
    release = _capacity(evidence["capacity_at_release"])
    if arm == "A" and any(row["host_main_bytes"] for row in release):
        raise ValueError("resident A unexpectedly has host main KV")
    outputs = evidence["outputs"]
    accuracy = summary.get("output_consistency", {})
    clocks = summary.get("gpu_clocks", {})
    public = dict(
        arm=arm, batch=batch, tp=tp, wave_identity=plan["identity"],
        requested_projection_backend=backend, marlin_extension_sha256=extension,
        projection_provenance="requested_only",
        ordered_input_identity=digest([row["input_sha"] for row in wave]),
        ordered_prompt_lengths=[row["length"] for row in wave],
        summary_kind=filenames[0], cadence=cadence,
        cuda_max_rank_step_ms=max(row["cuda_elapsed_ms"] for row in ranks) / MEASURED,
        cuda_nominal_tokens_s=evidence["cuda_tokens_per_s"],
        graph=dict(actual_batch=batch, decode_outputs_per_request=DECODE, native_overlap=True,
                   verified_imports=tp * batch, returned_per_rank=[row["returned_graphs"] for row in ranks],
                   timed_first_graph=WARM + 1, timed_last_graph=WARM + MEASURED),
        placement=_placement(arm, ranks, wave, tp), capacity_at_release=release,
        capacity_at_end=_capacity(evidence["capacity_at_end"]),
        gpu_clocks={index: {key: clock[key] for key in ("samples", "sm_mhz", "memory_mhz")}
                    for index, clock in clocks.items()},
        output_consistency={key: accuracy[key] for key in ("status", "matching_requests", "reference_arm")
                            if key in accuracy},
        independent_native_reference_verified=summary["independent_native_reference_verified"],
    )
    return public, [(row["first"], row["sha256"]) for row in outputs]


def aggregate(directories):
    runs, private_outputs = [], []
    for directory in directories:
        public, hashes = read_run(Path(directory))
        runs.append(dict(run=len(runs) + 1, **public))
        private_outputs.append(hashes)
    pairs = []
    for left, right in itertools.combinations(runs, 2):
        if any(left[key] != right[key] for key in ("tp", "batch", "wave_identity", "ordered_input_identity")):
            continue
        paired = list(zip(private_outputs[left["run"] - 1], private_outputs[right["run"] - 1], strict=True))
        pairs.append(dict(
            left_run=left["run"], right_run=right["run"], requests=len(paired),
            left_requested_projection_backend=left["requested_projection_backend"],
            right_requested_projection_backend=right["requested_projection_backend"],
            same_requested_projection=_projection_request(left) == _projection_request(right),
            boundary_matches=sum(a[0] == b[0] for a, b in paired),
            suffix_matches=sum(a[1] == b[1] for a, b in paired),
            full_matches=sum(a == b for a, b in paired),
        ))
    return dict(schema="minimax-sglang-clean-window-v1", runs=runs, same_wave_output_matches=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.directories), indent=2))


if __name__ == "__main__":
    main()
