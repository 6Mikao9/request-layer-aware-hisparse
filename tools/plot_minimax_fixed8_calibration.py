"""Render the verified fixed-wave TP8 B32 MiniMax calibration aggregate."""

import argparse
import json
from math import isfinite
from pathlib import Path


def render(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if (report.get("schema") != "minimax-fixed8-calibration-v1"
            or report["tp_size"] != 8 or report["batch"] != 32
            or [len(report["arms"][arm]["offloaded_layers"]) for arm in ("T0", "T8", "R8")] != [0, 8, 8]):
        raise ValueError("expected the verified TP8 B32 T0/T8/R8 calibration aggregate")
    arms = ("T0", "T8", "R8")
    series = ("cuda", "host")
    levels = ("T8_minus_T0", "R8_minus_T0")
    clocks = {kind: [report["arms"][arm]["clocks"][kind]["slowest_rank_step_ms"]
                     for arm in arms] for kind in series}
    changes = {kind: [report["contrasts"][level]["observed_step_ms"][kind] for level in levels]
               for kind in series}
    changes["predicted"] = [report["contrasts"][level]["predicted_step_ms"] for level in levels]
    if not all(isfinite(v) for group in (clocks, changes) for values in group.values() for v in values):
        raise ValueError("nonfinite calibration timings")
    if not all(v > 0 for values in clocks.values() for v in values):
        raise ValueError("nonpositive observed step")

    colors = {"cuda": "#245b86", "host": "#167e77", "predicted": "#a5581f"}
    labels = {"cuda": "CUDA event", "host": "Host clock", "predicted": "Historical prediction"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.5))
    fig.subplots_adjust(left=.09, right=.98, bottom=.26, top=.73, wspace=.32)
    fig.suptitle("MiniMax TP8 B32 fixed-wave latency calibration", x=.09, ha="left",
                 fontsize=16, fontweight="bold")
    start, stop = report["ordinals"]
    fig.text(.09, .865, f"Decode steps {start}–{stop}  |  One wave per arm  |  No confidence intervals",
             fontsize=9, color="#394e62")
    fig.legend(handles=[plt.Line2D([], [], marker="s", linestyle="", color=colors[k], label=labels[k])
                        for k in (*series, "predicted")], frameon=False, ncol=3, loc="upper left",
               bbox_to_anchor=(.08, .845))
    for ax, values, keys, names, title, ylabel in (
        (axes[0], clocks, series, ("Fully resident\nD (T0)", "Learned 8\n(T8)", "Random 8\n(R8)"),
         "A  Slowest-rank step time", "Milliseconds per decode step"),
        (axes[1], changes, (*series, "predicted"), ("T8 − T0", "R8 − T0"),
         "B  Increment over full residency", "Difference in milliseconds per step"),
    ):
        width = 0.22
        for j, key in enumerate(keys):
            x = [k + (j - (len(keys) - 1) / 2) * width for k in range(len(names))]
            bars = ax.bar(x, values[key], width=width, color=colors[key], zorder=3)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=8)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(names)), names)
        ax.axhline(0, color="#798794", linewidth=.75)
        ax.grid(axis="y", alpha=.23)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        flat = [v for group in values.values() for v in group]
        lo, hi = min(0, min(flat)), max(0, max(flat))
        spread = hi - lo or 1
        ax.set_ylim(lo - .19 * spread if lo < 0 else 0, hi + .21 * spread)

    suffix_matches = report["all_three_arm_exact_decode_suffix_matches"]
    qualification = ("Logit parity measured." if report["logit_parity_measured"]
                     else "Same-prefix logits/Top-K parity is not established.")
    fig.text(.09, .112, f"Identical decode suffixes across all three arms: {suffix_matches}/32. {qualification}",
             fontsize=9, color="#394e62")
    fig.text(.09, .066, "Fixed-batch latency only. This figure does not report an arrival-rate curve.",
             fontsize=9, color="#394e62")
    mean_input = report["profile_context_rows"] - (start + stop) / 2
    fig.text(.09, .022, f"Virtual PD | Mean input {mean_input:,.1f} tokens | Full CUDA Graph + native overlap | "
             f"GPU KV target {report['gpu_kv_target_bytes']:,} B/rank", fontsize=8, color="#394e62")
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=210)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path, help="verified analyzer JSON")
    parser.add_argument("--output", required=True, type=Path, help="output prefix for PNG and PDF")
    args = parser.parse_args()
    render(json.loads(args.aggregate.read_bytes()), args.output)


if __name__ == "__main__":
    main()
