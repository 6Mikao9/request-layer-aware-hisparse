"""Plot public same-backend pressure receipts and actual KV budgets together."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / "results/pr14-a100-20261129"
    read = lambda name: json.loads((root / name).read_text(encoding="utf-8"))
    batches = (16, 24)
    data = {}
    for batch in batches:
        sgl = read(f"minimax-tp4-marlin-abde{batch}.json")
        arms = {r["arm"]: r for r in sgl["runs"]}
        if set(arms) != set("ABDE"):
            raise ValueError("need completed A/B/D/E for each pressure point")
        for arm, row in arms.items():
            if row["batch"] != batch or row["requested_projection_backend"] != "marlin":
                raise ValueError("batch or projection backend differs")
            budgets = {c["device_main_and_index_bytes"] for c in row["capacity_at_release"]}
            if len(budgets) != 1:
                raise ValueError("rank KV budgets differ; plot them separately")
            data[batch, arm] = (row["cadence"]["whole_window_wave_tpot_ms"], budgets.pop()/2**30)
        c = read(f"minimax-tp4-c{batch}-auto-native.json")
        storage = c["actual_storage"] if "actual_storage" in c else c["storage"]
        budgets = {r["gpu_kv_storage_bytes"] for r in storage}
        if c["result"]["batch"] != batch or len(budgets) != 1:
            raise ValueError("invalid C pressure receipt")
        data[batch, "C"] = (c["result"]["client"]["mean_wave_tpot_ms"], budgets.pop()/2**30)

    fontpath = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(fontpath)) if fontpath.exists() else FontProperties()
    colors = ["#416b97", "#b56b2a", "#747a83", "#16867d", "#49a99e"]
    labels = ["A 全驻留", "B 原生 HiSparse", "C vLLM Hybrid*", "D 逐层性能版", "E 逐层平滑版"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    width = .145
    for j, ax in enumerate(axes):
        for i, (arm, label, color) in enumerate(zip("ABCDE", labels, colors)):
            xs = np.arange(len(batches)) + (i-2)*width
            ys = [data[b, arm][j] for b in batches]
            ax.bar(xs, ys, width=width*.95, color=color, label=label)
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(batches)), [f"B{b}" for b in batches], fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.yaxis.grid(alpha=.15)
        ax.set_ylim(0, ax.get_ylim()[1]*1.08)
    axes[0].set_title("客户端 TPOT（ms/步，越低越好）", fontproperties=font, fontsize=13)
    axes[1].set_title("每卡 GPU 主 KV＋索引预算（GiB）", fontproperties=font, fontsize=13)
    fig.suptitle("MiniMax TP4：投影后端对齐后，速度与实际容量同时报告", fontproperties=font, fontsize=17)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5,.18),
               ncol=5, prop=font, frameon=False)
    foot = [
        "相同有序 agent 请求前缀；输入约 8.4K–12.2K；虚拟 PD，512 新 D token；warm 32，测 256 步。",
        "相同 checkpoint／Marlin 投影，BF16 KV，Top-K 2048／hot4096；Graph＋overlap；0.94 自动定容，未手设总 token 上限。",
        "* C 的 KV 预算较大；B24 的 C/E 测窗含切换，C 含部分批次。B24 输出分歧未解决；单次性能诊断，非精度验收。",
    ]
    for i, text in enumerate(foot):
        fig.text(.035, .14-i*.043, text, fontproperties=font, fontsize=9, color="#444444")
    fig.tight_layout(rect=(0, .25, 1, .94))
    for ext in ("png", "pdf"):
        fig.savefig(root/f"minimax-tp4-marlin-pressure.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
