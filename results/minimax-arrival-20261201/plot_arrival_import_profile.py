"""Render the private-trace-free MiniMax arrival diagnostic aggregate."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def render(source, prefix):
    data = json.loads(source.read_bytes())
    trace = data["nsys"]
    ranks = trace["ranks"]
    if (data["profiled"] is not True or data["capture_phase"] != "precheck_rejected_drain"
            or [row["rank"] for row in ranks] != list(range(8))):
        raise ValueError("expected complete TP8 early-drain diagnostic")
    host = {
        key: [row["nvtx_host_wall"][key]["median"] / 1e6 for row in ranks]
        for key in ("commit_ns", "whole_restore_ns", "agree_ns")
    }
    waits = [row["commit_cuda_event_synchronize_ns"]["median"] / 1e3 for row in ranks]
    spans = [row["graph_gpu"]["gpu_span_ns"]["median"] / 1e6 for row in ranks]
    commits = {row["nvtx_host_wall"]["commit_ns"]["count"] for row in ranks}
    graphs = {row["graph_gpu"]["gpu_span_ns"]["count"] for row in ranks}
    if len(commits) != 1 or len(graphs) != 1:
        raise ValueError("expected common per-rank sample counts")
    inner = trace["analyzed_window_ns"] / 1e9
    outer = inner + 2 * trace["trim_each_edge_ns"] / 1e9

    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold", "axes.labelcolor": "#28374a",
                         "xtick.color": "#38485d", "ytick.color": "#38485d", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11, 6), facecolor="white")
    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1), left=.10, right=.97,
                           top=.73, bottom=.13, wspace=.29, hspace=.73)
    axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    fig.text(.1, .945, "MiniMax import and decode timing", fontsize=19,
             fontweight="bold", color="#192b40")
    fig.text(.1, .895, "TP8 · 25–29K real agent prompts · CUDA Graph + native overlap",
             color="#374b63", fontsize=11)
    fig.text(.1, .847, f"Profiled early drain after precheck rejection  |  "
                       f"{outer:.2f} s captured, {inner:.2f} s after trimming  |  "
                       f"{next(iter(commits))} commits and {next(iter(graphs))} Graphs per rank",
             color="#374b63", fontsize=10)
    x = list(range(8))
    ax = axes[0]
    for offset, key, label, color, marker in (
        (-.16, "commit_ns", "Complete commit", "#264d78", "o"),
        (0, "whole_restore_ns", "Whole restore", "#088178", "s"),
        (.16, "agree_ns", "TP agree", "#a1561c", "^"),
    ):
        ax.scatter([value + offset for value in x], host[key], label=label, c=color,
                   marker=marker, s=44, zorder=3, clip_on=False)
    ax.set_title("A  Host NVTX ranges", loc="left", pad=8)
    ax.set_ylabel("Median (ms)")
    ax.set_ylim(0, max(host["commit_ns"]) * 1.19)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncols=3,
              frameon=False, fontsize=9, borderaxespad=.3)
    for ax, values, title, ylabel, color in (
        (axes[1], waits, "B  Final CUDA event wait", "Median API time (µs)", "#785689"),
        (axes[2], spans, "C  Profiled CUDA Graph", "Median GPU span (ms)", "#397750"),
    ):
        ax.scatter(x, values, c=color, s=40, zorder=3)
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(values) * 1.18)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax in axes:
        ax.set_xlim(-.48, 7.48)
        ax.set_xticks(x)
        ax.grid(axis="y", color="#e4eaf0", linewidth=.8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bbc7d2")
        ax.tick_params(length=0)
    for ax in axes[1:]:
        ax.set_xlabel("Tensor-parallel rank", labelpad=4)
    fig.text(.1, .043, "Panel A shows separate medians of nested stages. This diagnostic does not report clean throughput.",
             color="#42566c", fontsize=9)
    fig.savefig(prefix.with_suffix(".png"), dpi=220)
    fig.savefig(prefix.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=here / "arrival-import-profile-v2.json")
    parser.add_argument("--output", type=Path, default=here / "arrival-import-profile-v2")
    options = parser.parse_args()
    render(options.input, options.output)
