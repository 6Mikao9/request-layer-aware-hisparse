"""Reproduce the public MiniMax TP4 null-block diagnosis figure (PNG and PDF)."""

import argparse
import json
from pathlib import Path
import sys


RESULTS = Path(__file__).resolve().parents[1] / "results" / "pr14-a100-20261129"
# Frozen public ABA receipt. The Nsight and corrected runs come from their JSON receipts.
OLD_ABA = (("C24a", 33.14307828125), ("C31", 23.1740168984375), ("C24b", 33.0213649453125))
BLUE, ORANGE, TEAL = "#2D678A", "#AB4B22", "#167D76"


def title(ax, label, font):
    ax.set_title(label, loc="left", fontproperties=font, fontsize=13, pad=12)


def clean(ax, runs, colors, labels, limit, font):
    for i, ((_, ms), color) in enumerate(zip(runs, colors)):
        ax.barh(i, ms, color=color, height=.50)
        ax.annotate(f"{ms:.2f}", (ms, i), xytext=(5, 0), textcoords="offset points",
                    va="center", color=color)
    ax.set_yticks(range(len(runs)), labels, fontproperties=font)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_xlabel("客户端 TPOT（ms/步）", fontproperties=font)


def profile(ax, data, font):
    title(ax, "2  旧版 Nsight 诊断", font)
    keys = [("MoE expert GEMM", "moe_expert_gemm"), ("KV resolve + gather", "kv_resolve_gather"),
            ("Index score + TopK", "index_score_topk")]
    for arm, color, offset in (("C24", BLUE, -.16), ("C31", ORANGE, .16)):
        run = data[arm]
        ax.scatter([run["kernel_work_ms"][key] for _, key in keys], [i + offset for i in range(3)],
                   color=color, s=42, label=arm, zorder=3)
        ax.scatter(run["graph_span_ms"], 3 + offset, marker="D", facecolors="white",
                   edgecolors=color, s=51, linewidths=1.6, zorder=3)
    ax.set_yticks(range(4), [label for label, _ in keys] + ["Graph span"])
    ax.set_ylim(3.56, -.58)
    ax.set_xlim(0, 40)
    ax.set_xlabel("ms/步", fontproperties=font)
    ax.legend(loc="upper right", frameon=False, ncols=2, columnspacing=.7)
    ax.text(0, -.24, "圆点为核耗时和，可能重叠。菱形为 Graph elapsed。",
            transform=ax.transAxes, fontproperties=font, fontsize=9)


def routing_table(ax, font):
    title(ax, "4  CUDA 实测地址路由", font)
    ax.set_axis_off()
    table = ax.table(cellText=[
        ["驻留表条目", "旧参数 128", "修正参数 0"],
        ["0  空块", "直接读 GPU 块 0（错误）", "从 host 换入 hot 缓冲区"],
        ["128  真实驻留块", "误判缺页，从 host 换入", "直接读 GPU 块 128"],
        ["127  真实驻留块", "直接读 GPU 块 127", "直接读 GPU 块 127"]],
        colWidths=[.23, .38, .39], bbox=[0, 0, 1, .93], cellLoc="left")
    table.auto_set_font_size(False)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E8F0F5" if row == 0 else ("#F5F8FA" if row % 2 else "#FFFFFF"))
        label = cell.get_text()
        label.set_fontproperties(font)
        label.set_fontsize(10.5)
        if col == 1 and row in (1, 2):
            label.set_color(ORANGE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/msyh.ttc"))
    args = parser.parse_args()
    deps = Path("C:/Users/DELL/.cache/hisparse-plot-deps")
    if deps.is_dir():
        sys.path.insert(0, str(deps))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    def read(name):
        return json.loads((args.results / name).read_text(encoding="utf-8"))

    evidence = read("minimax-c31-null-block-evidence.json")
    fixed = read("minimax-null-fixed-clean.json")
    corrected = [(arm, fixed[arm]["client"]["mean_wave_tpot_ms"]) for arm in ("C24", "C31")]
    repeat = " · ".join(f"{arm} {fixed[arm]['output_diversity']['single_token_requests']}/{fixed[arm]['batch']}"
                        for arm, _ in corrected)
    font = FontProperties(fname=str(args.font))
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "text.color": "#17263A",
                                "axes.edgecolor": "#D9E1E7"})
    fig = plt.figure(figsize=(15.5, 7.6), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.65, 1], width_ratios=[1, 1.44, 1],
                           left=.08, right=.97, bottom=.13, top=.83, hspace=.67, wspace=.75)
    a, b, c = (fig.add_subplot(grid[0, col]) for col in range(3))
    fig.text(.07, .95, "MiniMax TP4 · 空块哨兵诊断", fontproperties=font, fontsize=23, weight="bold")
    fig.text(.07, .899, "旧版异常结果已撤回。修正后的整模复测仍用于诊断。",
             fontproperties=font, fontsize=11, color="#45576A")
    title(a, "1  旧版 clean（已撤回）", font)
    clean(a, OLD_ABA, [BLUE, ORANGE, BLUE], ["C24a", "C31", "C24b"], 43, font)
    a.text(0, -.24, "C31 有 28/31 条请求重复单个普通 token。",
           transform=a.transAxes, fontproperties=font, fontsize=9, color=ORANGE)
    profile(b, evidence["profile"], font)
    title(c, "3  修正后 clean（诊断）", font)
    clean(c, corrected, [TEAL, TEAL], [arm for arm, _ in corrected], 162, font)
    c.text(0, -.19, f"重复单 token 请求数\n{repeat}。输出一致性待验收。",
           transform=c.transAxes, va="top", fontproperties=font, fontsize=9)
    for ax in (a, b, c):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.xaxis.grid(color="#DCE6EC")
        ax.set_axisbelow(True)
    routing_table(fig.add_subplot(grid[1, :]), font)
    gate = evidence["gate"]["cases"]
    fig.text(.07, .075, f"CUDA 门槛 {len(gate)} 项 · eager / Graph · 128 行 / 1 行逻辑块 · {gate[0]['row_bytes']} B/行",
             fontproperties=font, fontsize=10)
    fig.text(.07, .043, "修正后的 Nsight 结果待解析。旧版和修正后数据均不用于性能胜负。",
             fontproperties=font, fontsize=10, color="#526276")
    for suffix in ("png", "pdf"):
        fig.savefig(args.results / f"minimax-null-block-audit.{suffix}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
