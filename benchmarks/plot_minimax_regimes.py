"""Render public MiniMax B32 client regimes and rank management timing."""

import argparse
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1] / "results/pr14-a100-20261129"
DEPS = Path("C:/Users/DELL/.cache/hisparse-plot-deps")
COLORS = {"B": "#46668A", "D": "#087D72", "E": "#6B58A0", "C31": "#795422"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _positive(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid positive duration")
    return value


def _windows(rows, ranges):
    if isinstance(rows, dict):
        rows = [
            dict(value, start_frontier_d_ordinal=lo-1, end_frontier_d_ordinal=hi)
            for lo, hi in ranges
            for key, value in rows.items()
            if key in (f"D{lo}–{hi}", f"D{lo}-{hi}", f"{lo}-{hi}", f"{lo-1},{hi}")
        ]
    if [[row["start_frontier_d_ordinal"]+1, row["end_frontier_d_ordinal"]]
        for row in rows] != ranges:
        raise ValueError("client windows do not match common D ordinal ranges")
    return [_positive(row.get("cadence", row)["mean_wave_tpot_ms"]) for row in rows]


def load(root):
    regimes = _read(root / "minimax-tp4-b32-regimes.json")
    aggregate = _read(root / "minimax-tp4-bde32.json")
    runs = {run["arm"]: run for run in aggregate["runs"]}
    ranges = regimes["remaining_d_ordinal_ranges"]
    if (ranges != [[33, 160], [177, 288]]
            or regimes["excluded_d_ordinal_ranges"] != [[161, 176]]
            or set(runs) != set("BDE") or set(regimes["arms"]) != set("BDE")):
        raise ValueError("expected B32 B/D/E with the published split windows")
    if any((run["batch"], run["tp"], run["graph"]["decode_outputs_per_request"]) != (32, 4, 512)
           or run["graph"]["native_overlap"] is not True for run in runs.values()):
        raise ValueError("unexpected B32 comparison controls")
    for (lo, hi), level in zip(ranges, (32, 40), strict=True):
        for arm in "DE":
            segments = runs[arm]["placement"]["measured_window"]["segments"]
            matching = [row["offloaded_units"] for row in segments if row["first"] <= lo <= hi <= row["last"]]
            if matching != [level]:
                raise ValueError("retained window crosses the expected D/E residency state")

    scores = {arm: _windows(regimes["arms"][arm]["guard_excluded_windows"], ranges) for arm in "BDE"}
    ref = regimes.get("approximate_references", {}).get("C31")
    if ref is not None and "same_frontier_windows" in ref:
        scores["C31"] = _windows(ref["same_frontier_windows"], ranges)
    events = []
    for arm in "DE":
        for row in regimes["arms"][arm]["management_events"]:
            if row["rank_evidence_complete"] is not True:
                raise ValueError("management event lacks complete rank evidence")
            ordinal = row["effective_d_ordinal"]
            outside = not 32 < ordinal <= 288
            event = "切至 40 层" if ordinal == 169 else "同级扩容" if row["reason"] == "grow" else row["reason"]
            events.append((ordinal, arm, event, outside, 1000*_positive(row["max_rank_seconds"])))
    return ranges, scores, sorted(events), regimes["guard_steps"]


def draw(data, root, font_path):
    if DEPS.is_dir():
        sys.path.insert(0, str(DEPS))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    matplotlib.rcParams["pdf.fonttype"] = 42
    font = FontProperties(fname=str(font_path))
    legend_font = font.copy()
    legend_font.set_size(9)
    ranges, scores, events, guard = data
    fig, (main, management) = plt.subplots(1, 2, figsize=(12.2, 5.65),
                                          gridspec_kw={"width_ratios": [1.53, 1]})
    fig.subplots_adjust(left=.09, right=.975, bottom=.265, top=.765, wspace=.28)
    fig.suptitle("MiniMax TP4：B32 固定状态与管理事件", x=.055, y=.95, ha="left",
                 fontproperties=font, fontsize=20, color="#182638")
    fig.text(.055, .868, "客户端主测窗 D33–288 · 单独报告切换前后状态与管理耗时",
             fontproperties=font, fontsize=11, color="#4C5363")

    width = .18 if "C31" in scores else .21
    labels = {"B": "B 原生 HiSparse", "D": "D 逐层性能版",
              "E": "E 逐层平滑版", "C31": "vLLM B31（异常待复核）"}
    for i, (arm, values) in enumerate(scores.items()):
        offset = (i-(len(scores)-1)/2)*width
        centers = [index+offset for index in range(len(ranges))]
        style = dict(facecolor="none", edgecolor=COLORS[arm], hatch="///") if arm == "C31" else dict(color=COLORS[arm])
        main.bar(centers, values, width=width*.86, label=labels[arm], **style)
        for x, val in zip(centers, values, strict=True):
            main.annotate(f"{val:.2f}", (x, val), xytext=(0, 3), textcoords="offset points",
                          ha="center", fontsize=8.7, color="#202735")
    main.set_ylim(0, max(value for vals in scores.values() for value in vals)*1.22)
    main.set_title("固定状态窗口 · 客户端波次 TPOT", fontproperties=font, loc="left", fontsize=13, pad=9)
    main.set_ylabel("ms／步", fontproperties=font, fontsize=10)
    main.set_xticks(range(2), ["D33–160\nD/E 卸载 32 层", "D177–288\nD/E 卸载 40 层"],
                    fontproperties=font, fontsize=10)
    main.legend(loc="upper center", bbox_to_anchor=(.5,-.135), ncol=len(scores),
                prop=legend_font, frameon=False, columnspacing=.9, handlelength=1.25)

    for i, (ordinal, arm, event, outside, value) in enumerate(events):
        style = dict(facecolor="none", edgecolor=COLORS[arm], hatch="///") if outside else dict(color=COLORS[arm])
        management.bar(i, value, width=.55, **style)
        management.annotate(f"{value:.2f}", (i, value), xytext=(0, 4), textcoords="offset points",
                            ha="center", fontsize=9, color="#202735")
    management.set_ylim(0, max(row[-1] for row in events)*1.22)
    management.set_title("管理事件 · 最慢 rank 耗时", fontproperties=font, loc="left", fontsize=13, pad=9)
    management.set_ylabel("ms／事件", fontproperties=font, fontsize=10)
    management.set_xticks(range(len(events)), [f"{arm} · D{ordinal}\n{event}" + ("\n主测窗外" if outside else "")
                                               for ordinal,arm,event,outside,_ in events],
                          fontproperties=font, fontsize=9)
    for ax in (main, management):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.17, linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9EA8B8")
        ax.tick_params(axis="both", length=0, labelsize=9)
    notes = [
        "同序请求前缀 · TP4 · Marlin · BF16 KV · Graph＋overlap · 虚拟 PD · 每请求 512 个新 D token。",
        f"联合 guard 排除 D161–176（各 {guard} 步，启发式，非 Nsight 边界）。管理耗时取四 rank 最大值，客户端停顿由 SSE 独立测量。",
        "单轮性能诊断，独立续写精度未验收。" + (" C31 整段 23.82 ms/步，异常待同配置复核，不用于胜负判断。" if "C31" in scores else ""),
    ]
    for i, line in enumerate(notes):
        fig.text(.055, .112-i*.032, line, fontproperties=font, fontsize=9, color="#4C5363")
    for extension in ("png", "pdf"):
        fig.savefig(root / f"minimax-tp4-b32-regimes.{extension}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    draw(load(args.results_dir), args.results_dir, args.font)


if __name__ == "__main__":
    main()
