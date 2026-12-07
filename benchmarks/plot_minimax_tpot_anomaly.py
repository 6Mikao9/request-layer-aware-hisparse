"""Plot public aggregates for the MiniMax TP4 TPOT anomaly investigation.

Input JSON schema `minimax-tpot-anomaly-v1`:

* `clean_window`: shared client measurement window label (e.g. "D32 → D288").
* `clean`: object keyed by "C24a", "C31", "C24b". Each object contains
  `tpot_ms` (clean client wave TPOT for the stated window).
* `profile_window`: shared profile window and reducer label (optional).
* `profile`: object keyed by "C24", "C31", "SGL-A24". Each object may have
  `graph_span_ms` (elapsed), and `kernel_work_ms` (mapping from component to
  kernel-duration sum per step). Use a common reducer, units and component
  definitions across arms. Graph span is shown separately from kernel work.
* `placement`: ordered list of observations with `arm` (e.g. "C24a"),
  `point` (short observation label, e.g. "D33"), `resident_pages` and
  `host_only_pages` (classified prompt manager pages, same aggregation scope).
* `placement_scope`: short label disclosing the manager page/rank scope.
* `reserved_kv_bytes_per_rank`: optional mapping from placement arm to
  fixed GPU KV reservation bytes per rank. Rendered separately as text.

Missing or null observations are omitted. An empty section is labeled as
missing evidence. The input must contain public aggregate data only.

Usage: python -m benchmarks.plot_minimax_tpot_anomaly INPUT.json OUTPUT_STEM
"""

import argparse
import json
import math
from pathlib import Path
import sys


CLEAN_ORDER = ("C24a", "C31", "C24b")
PROFILE_ORDER = ("C24", "C31", "SGL-A24")
COLORS = {"C24": "#36618A", "C24a": "#36618A", "C24b": "#168078",
          "C31": "#B76228", "SGL-A24": "#675294"}


def measured(value, field):
    if value is None:
        return value
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")
    return value


def empty(ax, font):
    ax.text(.5, .48, "待补实测数据", transform=ax.transAxes, ha="center", va="center",
            color="#566473", fontproperties=font)
    ax.set_xticks([])
    ax.set_yticks([])


def clean_plot(ax, data, font):
    ax.set_title("1  客户端 TPOT · clean 复测", loc="left", fontproperties=font)
    clean = data.get("clean") or {}
    points = [(arm, measured((clean.get(arm) or {}).get("tpot_ms"), f"clean.{arm}.tpot_ms"))
              for arm in CLEAN_ORDER]
    points = [(arm, value) for arm, value in points if value is not None]
    if not points:
        empty(ax, font)
        return
    for i, (arm, value) in enumerate(points):
        ax.barh(i, value, color=COLORS[arm], height=.56)
        ax.annotate(f"{value:.2f} ms", (value, i), xytext=(6, 0), textcoords="offset points",
                    va="center")
    ax.set_yticks(range(len(points)), ["C31（异常负载）" if arm == "C31" else arm
                                     for arm, _ in points], fontproperties=font)
    ax.invert_yaxis()
    ax.set_xlim(0, max((value for _, value in points), default=0) * 1.20 or 1)
    ax.set_xlabel(data.get("clean_window", "") + "    ·    C31 输出异常，结果仅供诊断",
                  fontproperties=font)
    ax.xaxis.grid(alpha=.18)


def profile_plot(ax, data, font):
    ax.set_title("2  Profiling · 按组件比较", loc="left", fontproperties=font)
    runs = data.get("profile") or {}
    profile = {arm: runs[arm] for arm in PROFILE_ORDER if runs.get(arm)}
    work = {arm: {name: measured(value, f"profile.{arm}.{name}")
                  for name, value in (run.get("kernel_work_ms") or {}).items() if value is not None}
            for arm, run in profile.items()}
    spans = {arm: measured(run["graph_span_ms"], f"profile.{arm}.graph_span_ms")
             for arm, run in profile.items() if run.get("graph_span_ms") is not None}
    names = list(dict.fromkeys(name for values in work.values() for name in values))
    if not names and not spans:
        empty(ax, font)
        return
    for i, arm in enumerate(PROFILE_ORDER):
        shift = .22 * (i - 1)
        points = [(pos + shift, work[arm][name]) for pos, name in enumerate(names)
                  if name in work.get(arm, {})]
        if points:
            ys, xs = zip(*points)
            ax.scatter(xs, ys, color=COLORS[arm], s=43, label=arm)
        if arm in spans:
            ax.scatter(spans[arm], len(names) + shift, marker="D", facecolors="none",
                       edgecolors=COLORS[arm], s=52, label=None if points else arm)
    if spans:
        names.append("Graph span（elapsed）")
    ax.set_yticks(range(len(names)), names, fontproperties=font)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.xaxis.grid(alpha=.18)
    ax.legend(loc="upper right", frameon=False, ncols=len(profile), fontsize=9)
    note = "ms/步 · 组件时间为 kernel 耗时和，可能互相重叠；空心菱形为 Graph span"
    if data.get("profile_window"):
        note = f"{data['profile_window']}\n{note}"
    ax.set_xlabel(note, fontproperties=font)


def placement_plot(ax, data, font):
    ax.set_title("3  Prompt KV 放置 · manager 页", loc="left", fontproperties=font)
    points = []
    for row in data.get("placement") or []:
        resident = measured(row.get("resident_pages"), "placement.resident_pages")
        host = measured(row.get("host_only_pages"), "placement.host_only_pages")
        if resident is not None and host is not None:
            if type(resident) is not int or type(host) is not int:
                raise ValueError("placement page counts must be integers")
            points.append((row["arm"], row["point"], resident, host))
    if not points:
        empty(ax, font)
        return
    arms, labels, resident, host = zip(*points)
    xs = range(len(points))
    ax.bar(xs, resident, color="#168078", label="GPU 驻留")
    ax.bar(xs, host, bottom=resident, color="#BE793A", label="仅 host")
    ax.set_xticks(xs, [f"{arm}\n{label}" for arm, label in zip(arms, labels)], fontproperties=font)
    ax.set_ylabel("已分类页数", fontproperties=font)
    ax.legend(loc="upper right", frameon=False, ncols=2, prop=font)
    totals = [r + h for r, h in zip(resident, host)]
    ax.set_ylim(0, max(totals) * 1.28 or 1)
    for i, (h, total) in enumerate(zip(host, totals)):
        ratio = f"{h / total:.1%}" if total else "—"
        ax.annotate(ratio, (i, total), xytext=(0, 4), textcoords="offset points", ha="center")
    note = "柱上标注仅 host 页占比。页数反映放置；GPU KV 固定预留按字节另报。"
    reserve = data.get("reserved_kv_bytes_per_rank") or {}
    known = [(arm, measured(reserve[arm], f"reserved_kv_bytes_per_rank.{arm}"))
             for arm in dict.fromkeys(arms) if reserve.get(arm) is not None]
    if known:
        note += "\n固定预留（每 rank） " + "    ".join(f"{arm} {value / 2**30:.2f} GiB" for arm, value in known)
    if data.get("placement_scope"):
        note += "\n" + data["placement_scope"]
    ax.set_xlabel(note, fontproperties=font)
    ax.yaxis.grid(alpha=.18)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output_stem", type=Path)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if data.get("schema") != "minimax-tpot-anomaly-v1":
        parser.error("expected minimax-tpot-anomaly-v1")
    if not args.font.is_file():
        parser.error("Chinese font unavailable; provide --font")

    bundled_deps = Path("C:/Users/DELL/.cache/hisparse-plot-deps")
    if bundled_deps.is_dir():
        sys.path.insert(0, str(bundled_deps))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    matplotlib.rcParams["pdf.fonttype"] = 42
    font = FontProperties(fname=str(args.font))
    profile = data.get("profile") or {}
    profile_rows = {component for arm in PROFILE_ORDER for component, value in
                    ((profile.get(arm) or {}).get("kernel_work_ms") or {}).items()
                    if value is not None}
    fig, axes = plt.subplots(3, 1, figsize=(11.4, 7.8 + .34 * len(profile_rows)),
                             layout="constrained", height_ratios=[1, 1 + .13 * len(profile_rows), 1.35])
    fig.suptitle("MiniMax TP4 · TPOT 异常排查", fontproperties=font, fontsize=19)
    for ax, plot in zip(axes, (clean_plot, profile_plot, placement_plot)):
        plot(ax, data, font)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    for suffix in ("png", "pdf"):
        fig.savefig(args.output_stem.parent / f"{args.output_stem.name}.{suffix}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
