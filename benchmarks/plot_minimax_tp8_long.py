"""Compare TP8/B32 clean A, automatic D and random R using aggregate-only metrics."""

import argparse
import json
import math
from pathlib import Path

from benchmarks.summarize_minimax_sgl_runs import read_run


BATCH = 32
WINDOW = (33, 288)
LABELS = {"A": "A native resident", "D": "D automatic", "R": "R random 20261130"}


def read_metrics(path, label):
    directory = path.is_dir()
    row = read_run(path)[0] if directory else json.loads(path.read_text(encoding="utf-8"))
    if row["tp"] != 8 or row["batch"] != BATCH or row["arm"] not in (
        ("D", "R") if label == "R" else (label,)
    ):
        raise ValueError(f"{label}: wrong arm or TP8/B32 geometry")
    if directory:
        graph = row["graph"]
        capacity = row["capacity_at_release"] + row["capacity_at_end"]
        budgets = {entry["device_main_and_index_bytes"] for entry in capacity}
        if len(budgets) != 1 or len(capacity) != 16:
            raise ValueError(f"{label}: rank budget changed or evidence is incomplete")
        window = graph["timed_first_graph"], graph["timed_last_graph"]
        decode = graph["decode_outputs_per_request"]
        cuda_ms, client = row["cuda_max_rank_step_ms"], row["cadence"]
        placement = row["placement"]
        measured = placement.get("measured_window", {})
        state = measured.get("kind", "native resident" if label == "A" else "unavailable")
        if measured:
            start, end = measured["first"], measured["last"]
            if (start, end) != WINDOW:
                raise ValueError(f"{label}: residency evidence uses a different window")
            counts = sorted({segment["offloaded_units"] for segment in measured["segments"]})
            state += f" ({'/'.join(map(str, counts))} offloaded layers)"
        budget, = budgets
        identity = tuple(row[key] for key in ("wave_identity", "ordered_input_identity",
                                              "requested_projection_backend",
                                              "marlin_extension_sha256"))
    else:
        if row["schema"] != "minimax-tp8-auto-long-clean-v1" or label != "D":
            raise ValueError("expected a completed run directory or the original D aggregate")
        window, decode = tuple(row["window"]), row["decode_steps"]
        cuda_ms, client = row["cuda_step_ms"], row["client"]
        budget = row["same_gpu_budget_bytes"]
        capacity = row["capacity"]
        layers = row["offloaded_layers_by_rank"]
        if (len(capacity) != 8 or len(layers) != 8
                or any(entry["device_main_and_index_bytes"] != budget for entry in capacity)):
            raise ValueError("D: inconsistent eight-rank aggregate budget")
        state = ("all resident at T0" if layers == [[] for _ in range(8)]
                 and all(entry["active_level"] == 0 for entry in capacity)
                 else "see source aggregate")
        identity = None
    if window != WINDOW or decode != 512:
        raise ValueError(f"{label}: expected full 512 steps and D33–D288 measurement")
    if (not client["wave_frontiers_complete"] or client["per_request_tpot_sample_count"] != BATCH
            or client["nominal_progress_tokens"] != BATCH * 256):
        raise ValueError(f"{label}: incomplete measured client cohort")
    client_ms, rate = client["per_request_tpot_p50_ms"], client["actual_window_received_tokens_s"]
    if not all(math.isfinite(value) and value > 0 for value in (budget, cuda_ms, client_ms, rate)):
        raise ValueError(f"{label}: invalid timing or budget")
    return dict(budget=budget, cuda_ms=cuda_ms, client_ms=client_ms, rate=rate, state=state,
                identity=identity, suffix_matches=row.get("output_consistency", {}).get("matching_requests"))


def table(metrics):
    lines = [
        "TP8 · B32 · D33–D288 (256 measured steps) · Performance only",
        "",
        "| Arm | CUDA ms/step | Client p50 TPOT (ms) | Client received tokens/s | Main + index B/rank | Placement | Reference suffix matches |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for key, label in LABELS.items():
        row = metrics.get(key)
        if row is None:
            lines.append(f"| {label} | — | — | — | — | Pending | — |")
            continue
        matches = "—" if row["suffix_matches"] is None else f"{int(row['suffix_matches'])}/32"
        lines.append(f"| {label} | {row['cuda_ms']:.4f} | {row['client_ms']:.4f} | "
                     f"{row['rate']:.2f} | {row['budget']:,} | {row['state']} | {matches} |")
    lines.extend(["", "CUDA uses the slowest rank's timed window divided by 256. Client TPOT is the",
                  "median of per-request TPOTs. Throughput uses actual received tokens in the measured window.",
                  "Reference suffix agreement describes observed token equality only. No strict numerical qualification."])
    if any(row["identity"] is None for row in metrics.values()):
        lines.append("The original D aggregate does not attest cross-arm wave or projection identity.")
    return "\n".join(lines)


def plot(metrics, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, metric, title in zip(
        axes, ("client_ms", "rate"), ("Client p50 TPOT (ms)", "Client received tokens/s"), strict=True
    ):
        for i, (key, label) in enumerate(LABELS.items()):
            if key in metrics:
                value = metrics[key][metric]
                bar = ax.bar(i, value, color=("#435f78", "#187972", "#94621f")[i])
                ax.bar_label(bar, fmt="%.2f", padding=4)
            else:
                ax.text(i, 0.05, "Pending", ha="center", transform=ax.get_xaxis_transform())
        ax.set_xticks(range(len(LABELS)), list(LABELS.values()))
        ax.set_title(title)
        ax.margins(y=0.2)
    figure.suptitle("MiniMax TP8 B32 · D33–D288 · Performance only")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in LABELS:
        parser.add_argument(f"--{key.lower()}", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    metrics = {key: read_metrics(path, key) for key in LABELS if (path := getattr(args, key.lower()))}
    if not metrics:
        parser.error("provide at least one run")
    identities = {row["identity"] for row in metrics.values()} - {None}
    if len(identities) > 1 or len({row["budget"] for row in metrics.values()}) > 1:
        parser.error("verified run identity or actual main/index budget differs")
    print(table(metrics))
    if args.plot:
        plot(metrics, args.plot)


if __name__ == "__main__":
    main()
