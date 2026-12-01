"""Read sealed MiniMax D/E runs without publishing private request data.

Pass a JSON manifest with runs, an explicit list of
{directory, source_sha256, checkpoint_sha256} objects. Digests identify the
frozen source bundle and weights. Set use_for_boundary=false on a superseded
attempt to retain its status without adding another trial at the same B.
Optional path_map {"container": "local"}
remaps absolute paths in the recorded command, such as /job/config/D.json.
The directories themselves are local paths relative to the manifest.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from benchmarks.minimax_pd_steady import wave_identity
from benchmarks.minimax_residency_boundary import DECODE, MEASURED, WARM, classify, summarize


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def local_path(value, base, path_map):
    for container in sorted(path_map, key=len, reverse=True):
        prefix = container.rstrip("/")
        if value == prefix or value.startswith(prefix + "/"):
            return base / path_map[container] / value[len(prefix):].lstrip("/")
    return base / value


def series_identity(base, root, spec, plan, path_map):
    command = plan["cmd"].copy()
    batch = plan["batch"]
    for option in ("--port", "--max-running-requests", "--cuda-graph-config",
                   "--hisparse-elastic-config"):
        if command.count(option) != 1:
            raise ValueError(f"expected one {option} in the recorded command")
    batch_idx = command.index("--max-running-requests") + 1
    graph_idx = command.index("--cuda-graph-config") + 1
    config_idx = command.index("--hisparse-elastic-config") + 1
    graph = json.loads(command[graph_idx])
    if (int(command[batch_idx]) != batch or graph["decode"]["backend"] != "full"
            or graph["decode"]["bs"] != [batch] or graph["prefill"]["backend"] != "disabled"):
        raise ValueError("Graph configuration does not match the batch-only search")
    config = read(local_path(command[config_idx], base, path_map))
    ctrl = config["controller"]
    if (config["model"] != "minimax_m3"
            or config["mode"] != {"D": "steady", "E": "smooth"}[plan["arm"]]
            or config["layers"].get("always_offload")
            or ctrl["initial_level"] != 0 or ctrl["min_level"] != 0 or ctrl["max_level"] <= 0
            or config.get("slo") is not None or config["features"].get("slo_admission") is not False):
        raise ValueError("expected a pressure-only resident-first policy")
    for key in ("source_sha256", "checkpoint_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", spec[key]):
            raise ValueError("invalid source or checkpoint digest")
    command[batch_idx] = "<batch>"
    graph["decode"]["bs"] = ["<batch>"]
    command[graph_idx] = graph
    command[config_idx] = config
    command[command.index("--port") + 1] = "<port>"
    command[0] = "<python>"
    # Use executable source identity only. A pair receipt, wave identity, or
    # import/export digest is intentionally unique to a batch prefix.
    receiver = read(root / "tp4-receiver-overlay.json")
    sparse = read(root / "sparse-kernel-overlay.json")
    return digest(dict(
        command=command, source=spec["source_sha256"], checkpoint=spec["checkpoint_sha256"],
        receiver={key: receiver[key] for key in ("variant", "source_sha256", "patched_sha256")},
        sparse={key: sparse[key] for key in ("source_sha256", "patched_sha256")},
        **{key: plan[key] for key in ("arm", "tp_size", "split", "steps", "warm", "decode_outputs",
                                     "stream", "host_budget_gib_per_rank", "requested_host_ratio")},
    ))


def checked_ranks(root, wave, summary):
    events = root / "events"
    ranks = []
    expected = {"start_ordinal": WARM + 1, "stop_ordinal_exclusive": WARM + MEASURED + 1,
                "real_B": len(wave), "native_overlap": True, "profile_range": None}
    for rank in range(4):
        path = events / f"steady-rank-{rank}.json"
        if not path.is_file():
            continue
        row = read(path)
        if (row["rank"] != rank or any(row[key] != value for key, value in expected.items())
                or row["returned_graphs"] not in (DECODE, DECODE + 1)
                or row["outputs"] != summary["outputs"]):
            raise ValueError("rank receipt differs from clean wave summary")
        imports = 0
        for entry in wave:
            rid = entry["rid"]
            if not re.fullmatch(r"b1-import-[a-f0-9]{16}", rid):
                raise ValueError("invalid private receipt key")
            source = events / rid / f"import-rank-{rank}.json"
            if not source.is_file():
                continue
            receipt = read(source)
            if any(receipt[key] != value for key, value in dict(
                rank=rank, manifest=entry["sha"], rows=entry["length"], readback_layers=60,
                first_token=entry["first"], rid_sha256=sha256(rid.encode()).hexdigest(),
            ).items()):
                raise ValueError("file import receipt does not bind its sealed request")
            imports += 1
        ranks.append(dict(row, import_readbacks=imports))
    return ranks


def window_evidence(rank):
    trace = rank["transition_trace"]
    entries = [trace["first_decode"], *trace["committed"]]
    start, stop = WARM + 1, WARM + MEASURED
    segments = []
    for i, entry in enumerate(entries):
        end = entries[i + 1]["ordinal"] - 1 if i + 1 < len(entries) else DECODE
        lo, hi = max(start, entry["ordinal"]), min(stop, end)
        if lo <= hi:
            segments.append(dict(first=lo, last=hi, level=entry["level"],
                                 offloaded_layers=entry["offloaded_layers"],
                                 offloaded_units=entry["offloaded_units"], total_units=entry["total_units"]))
    fills = [dict(ordinal=1, fill_pending=entries[0]["fill_pending"]), *rank.get("fill_changes", [])]
    pending = any(change["fill_pending"] and change["ordinal"] <= stop
                  and (i + 1 == len(fills) or fills[i + 1]["ordinal"] > start)
                  for i, change in enumerate(fills))
    if len(segments) != 1 or pending:
        kind = "contains-transition"
    elif segments[0]["offloaded_units"] == 0:
        kind = "homogeneous-resident"
    elif segments[0]["offloaded_units"] < segments[0]["total_units"]:
        kind = "homogeneous-mixed"
    else:
        kind = "homogeneous-offloaded"
    return dict(first=start, last=stop, kind=kind, segments=segments)


def public_state(row):
    layers = row["offloaded_layers"]
    if (type(row["level"]) is not int or not 0 <= row["level"] <= 60
            or type(row["fill_pending"]) is not bool or row["total_units"] != 60
            or len(layers) != row["offloaded_units"] or len(set(layers)) != len(layers)
            or any(type(layer) is not int or not 0 <= layer < 60 for layer in layers)):
        raise ValueError("invalid MiniMax committed layer state")
    return {key: row[key] for key in ("ordinal", "level", "fill_pending", "offloaded_layers",
                                     "offloaded_units", "total_units")}


def load_trial(base, spec, path_map):
    root = base / spec["directory"]
    plan, wave = read(root / "plan.json"), read(root / "wave.json")
    if (plan["arm"] not in ("D", "E") or plan["tp_size"] != 4 or plan["batch"] != len(wave)
            or (plan["warm"], plan["steps"], plan["decode_outputs"]) != (WARM, MEASURED, DECODE)
            or wave_identity(wave, 4) != plan["identity"]
            or any(type(entry["length"]) is not int or entry["length"] < 1 for entry in wave)):
        raise ValueError("wrong MiniMax boundary run plan or ordered wave")
    trial = dict(arm=plan["arm"], tp=4, batch=len(wave), status="missing-completion",
                 input_sha256=[entry["input_sha"] for entry in wave],
                 series_sha256=series_identity(base, root, spec, plan, path_map))
    result = dict(wave_identity=plan["identity"], ordered_prompt_lengths=[entry["length"] for entry in wave])
    candidates = ("complete.json", "performance-complete.json", "diagnostic-summary.json")
    name = next((name for name in candidates if (root / name).is_file()), None)
    if name is None:
        return trial, dict(result, **classify(trial))
    summary = read(root / name)
    if (not summary.get("client_outputs_verified")
            or any(summary[key] != plan[key] for key in ("identity", "arm", "tp_size", "batch", "steps"))
            or summary["warmup_steps"] != WARM or summary["profile_range"] is not None):
        raise ValueError("summary differs from the verified clean run")
    accuracy = summary["output_consistency"]
    if accuracy["status"] == "reference_wave_mismatch":
        trial["status"] = "reference-wave-mismatch"
        return trial, dict(result, **classify(trial))
    if any(output["decode_count"] != DECODE or output["rid"] != item["rid"]
           for output, item in zip(summary["outputs"], wave, strict=True)):
        raise ValueError("wrong verified output length or order")
    trial.update(status="completed", ranks=checked_ranks(root, wave, summary))
    verdict = classify(trial)
    if verdict["placement"] != "unknown":
        first = trial["ranks"][0]
        fields = ("import_state", "transition_trace", "fill_changes")
        if any(any(rank.get(key) != first.get(key) for key in fields) for rank in trial["ranks"][1:]):
            trial["status"] = "rank-layer-timeline-mismatch"
            verdict = classify(trial)
    result.update(verdict, summary_kind=name, output_consistency=accuracy["status"],
                  independent_native_reference_verified=summary["independent_native_reference_verified"],
                  matching_requests=accuracy.get("matching_requests"))
    if verdict["placement"] != "unknown":
        rank0 = trial["ranks"][0]
        trace = rank0["transition_trace"]
        result.update(import_state=public_state(rank0["import_state"]),
                      transition_trace=dict(first_decode=public_state(trace["first_decode"]),
                                            committed=list(map(public_state, trace["committed"])),
                                            complete_through=trace["complete_through"]),
                      full_batch_graph_steps_per_rank=[len(rank["full_graph_ordinals"]) for rank in trial["ranks"]],
                      window=window_evidence(rank0))
        clocks = [rank["cuda_elapsed_ms"] for rank in trial["ranks"]]
        if any(not math.isfinite(ms) or ms <= 0 for ms in clocks):
            raise ValueError("invalid clean CUDA clock")
        result.update(cuda_max_rank_step_ms=max(clocks) / MEASURED,
                      cuda_tokens_s=1000 * len(wave) * MEASURED / max(clocks))
        result["client_cadence"] = {key: summary["client_cadence"][key]
                                    for key in ("whole_window_tokens_s", "per_request_tpot_p50_ms",
                                                "per_request_tpot_p95_ms")
                                    if key in summary.get("client_cadence", {})}
        result["gpu_clocks"] = {index: {key: value[key] for key in ("samples", "sm_mhz", "memory_mhz")}
                                for index, value in summary.get("gpu_clocks", {}).items()}
    return trial, result


def aggregate(manifest_path):
    manifest = read(manifest_path)
    arms, excluded = {}, {}
    for spec in manifest["runs"]:
        trial, result = load_trial(manifest_path.parent, spec, manifest.get("path_map", {}))
        if spec.get("use_for_boundary", True):
            arms.setdefault(trial["arm"], []).append((trial, result))
        else:
            excluded.setdefault(trial["arm"], []).append(result)
    report = {}
    for arm, runs in arms.items():
        trials = [trial for trial, _ in runs]
        summary = summarize(trials)
        summary["trials"] = sorted((result for _, result in runs), key=lambda result: result["batch"])
        report[arm] = summary
    for arm, attempts in excluded.items():
        report.setdefault(arm, dict(arm=arm, boundary=None, trials=[]))["excluded_attempts"] = attempts
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(aggregate(args.manifest), indent=2))


if __name__ == "__main__":
    main()
