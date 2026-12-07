"""Plot the standalone A-v13 finite-window output evidence."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(report, capacity, prefix, execution=None):
    method = report["method"]
    points = sorted(report["points"], key=lambda row: row["target_rps"])
    if (report["comparison_scope"] != "independent_resident_capacity"
            or report["selection_contrast"] is not False or len(points) != 3
            or (method["bins"], method["bin_seconds"]) != (12, 10)
            or any(point["arm"] != "A" or point["independent_capacity_status"] != "overload"
                   or point["original_verdict"]["steady_tokens_s"] is not None
                   or point["served_output"]["flat"] is not True
                   or len(point["served_output"]["bin_output_tokens_s"]) != 12 for point in points)):
        raise ValueError("expected the three verified independent A-v13 overload observations")

    palette = ("#176d79", "#a25b20", "#62508c")
    markers = ("o", "s", "D")
    rates = [point["target_rps"] for point in points]
    means = [point["served_output"]["output_tokens_s"] for point in points]
    capacity_points = sorted(capacity["points"], key=lambda row: row["target_rps"])
    identity = capacity["identity"]
    budget, = capacity["resident_budget_evidence"]
    target_bytes = identity["fixed_kv_budget_bytes"]
    if (capacity["comparison_scope"] != report["comparison_scope"]
            or capacity["selection_contrast"] is not False or identity["tp_size"] != "8"
            or budget["fixed_profile_target_bytes"] != target_bytes
            or [(row["target_rps"], row["observed_tokens_s"]) for row in capacity_points]
            != list(zip(rates, means, strict=True))):
        raise ValueError("capacity settings do not match the plotted observations")
    # The verified 16-source bank stores one BF16 K, V and index row per layer.
    source_count = 16
    bytes_per_prompt_token = 3 * 60 * 128 * 2
    mean_prompt = identity["pinned_source_bank_bytes_per_rank"] / (source_count * bytes_per_prompt_token)
    if execution is not None:
        measured = sorted(execution["points"], key=lambda row: row["target_rps"])
        if (execution["preparation_sha256"] != report["preparation_sha256"]
                or execution["rank_events_sha256"][0] != report["rank_zero_events_sha256"]
                or [row["target_rps"] for row in measured] != rates
                or any([rank["rank"] for rank in row["ranks"]] != list(range(8)) for row in measured)
                or any(not rank["measured_steps_covered_by_complete_flushes"]
                       or not rank["pre_window_flush_seen"] or not rank["post_window_flush_seen"]
                       or any((item["actual_batch"], item["graph_bucket"], item["full_graph"],
                               item["native_overlap"]) != (32, 32, True, True)
                              for item in rank["actual_batch_by_graph_bucket"])
                       for row in measured for rank in row["ranks"])):
            raise ValueError("execution evidence does not prove the same A-v13 B32 observations")
    centers = [5 + 10 * i for i in range(12)]
    ink, muted = "#142531", "#485963"
    with plt.rc_context({"font.size": 10, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#bcc7cc", "pdf.fonttype": 42}):
        figure, (top, bottom) = plt.subplots(2, 1, figsize=(8.8, 7.7))
        figure.subplots_adjust(left=.12, right=.965, top=.755, bottom=.194, hspace=.54)
        figure.text(.12, .96, "MiniMax TP8 fully resident decode", color=ink,
                    fontsize=19, fontweight="bold", va="top")
        figure.text(.12, .912, "A-v13  /  Saturated output with growing server queues", color=muted,
                    fontsize=11, va="top")
        figure.text(.12, .879, "All three 120 s windows passed the finite-window output flatness checks.",
                    color=muted, fontsize=9.5, va="top")
        figure.text(.12, .843, f"Virtual PD  |  {source_count} source prompts cycled  |  "
                    f"Mean input {mean_prompt:,.1f} tokens  |  512 new decode tokens/request",
                    color=muted, fontsize=8.6, va="top")
        figure.text(.12, .822, f"TP8 CUDA Graph with native overlap  |  GPU KV target {target_bytes:,} B/rank",
                    color=muted, fontsize=8.6, va="top")
        if execution is not None:
            figure.text(.12, .801, "All 8 ranks: actual B32, Graph B32, zero padding in complete interior flushes.",
                        color=muted, fontsize=8.6, va="top")

        for axis in (top, bottom):
            axis.grid(axis="y", color="#e3eaed", linewidth=.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        top.set_title("Full-window served output", loc="left", fontsize=12, color=ink, fontweight="bold")
        top.set(xlabel="Offered arrival rate (req/s)", ylabel="Decode tokens/s")
        top.set_xticks(rates, [f"{rate:g}" for rate in rates])
        top.set_xlim(1.50, 2.10)
        top.set_ylim(778, 807)
        top.set_yticks([780, 790, 800])

        bottom.set_title("Served output in twelve 10 s bins", loc="left", fontsize=12, color=ink, fontweight="bold")
        bottom.set(xlabel="Seconds into the measured window (bin center)", ylabel="Decode tokens/s")
        bottom.set_xticks(range(0, 121, 20))
        bottom.set_xlim(0, 120)
        bin_rates = [rate for point in points for rate in point["served_output"]["bin_output_tokens_s"]]
        bottom.set_ylim(min(bin_rates) - 9, max(bin_rates) + 11)
        for point, rate, average, color, marker in zip(points, rates, means, palette, markers, strict=True):
            top.scatter(rate, average, marker="x", color=color, s=104, linewidths=2.4, zorder=3)
            excess = point["original_verdict"]["flow_balance"]["arrivals_minus_completions"]
            top.annotate(f"{average:.2f}\n+{excess} requests", (rate, average), xytext=(0, 8),
                         textcoords="offset points", ha="center", va="bottom", color=color, fontsize=9)
            bottom.plot(centers, point["served_output"]["bin_output_tokens_s"], color=color, marker=marker,
                        markersize=3.9, linewidth=1.45, label=f"{rate:g} req/s")
            bottom.axhline(average, color=color, alpha=.47, linewidth=1, linestyle=(0, (3, 3)))
        bottom.legend(loc="upper right", frameon=False, ncol=3, fontsize=8.8)
        figure.text(.12, .105, "Top labels show native arrivals minus completions. Dashed lines show each run's mean.",
                    color=muted, fontsize=8.4)
        figure.text(.12, .075, f"Client SSE delivery after {identity['warmup_s']} s warmup. "
                    "Queue stability failed at every offered rate.",
                    color=muted, fontsize=8.4)
        figure.text(.12, .045, "Independent A-only sweep. No confidence intervals, SLO assessment, or paired speedup.",
                    color=muted, fontsize=8.4)
        try:
            for suffix in (".png", ".pdf"):
                figure.savefig(prefix.with_suffix(suffix), dpi=200)
        finally:
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--capacity-report", type=Path,
                        help="matched capacity report (defaults to fully-resident-capacity-v13.json beside input)")
    parser.add_argument("--output", type=Path, required=True, help="PNG/PDF output prefix")
    parser.add_argument("--execution-report", type=Path, help="optional measured batch/Graph evidence")
    args = parser.parse_args()
    capacity = args.capacity_report or args.input.with_name("fully-resident-capacity-v13.json")
    plot(json.loads(args.input.read_text(encoding="utf-8")),
         json.loads(capacity.read_text(encoding="utf-8")), args.output,
         json.loads(args.execution_report.read_text(encoding="utf-8")) if args.execution_report else None)


if __name__ == "__main__":
    main()
