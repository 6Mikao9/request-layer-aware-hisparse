"""Plot published B16 backend-alignment receipts, not an algorithm speedup claim."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def main():
    root = Path(__file__).resolve().parents[1] / "results/pr14-a100-20261129"
    sgl = json.loads((root / "minimax-tp4-marlin-abde16.json").read_text(encoding="utf-8"))
    c = json.loads((root / "minimax-tp4-c16-auto-native.json").read_text(encoding="utf-8"))
    runs = {r["arm"]: r for r in sgl["runs"]}
    # Read C's same D32-to-D288 client metric explicitly, never GPU kernel sums.
    result = c["result"]
    def find_metric(value):
        if isinstance(value, dict):
            for key in ("whole_window_wave_tpot_ms", "client_wave_tpot_ms", "mean_wave_tpot_ms"):
                if key in value:
                    return float(value[key])
            for child in value.values():
                found = find_metric(child)
                if found is not None:
                    return found
        return None
    c_ms = find_metric(result)
    if c_ms is None:
        raise ValueError("C receipt lacks the common client TPOT metric")
    fontpath = Path("C:/Windows/Fonts/msyh.ttc")
    font = FontProperties(fname=str(fontpath)) if fontpath.exists() else FontProperties()
    labels = ["A  SGLang 全驻留", "B  SGLang 原生 HiSparse", "C  vLLM Hybrid（全驻留）*",
              "D  逐层性能版（全驻留）", "E  逐层平滑版（全驻留）"]
    values = [runs[a]["cadence"]["whole_window_wave_tpot_ms"] for a in "AB"] + [c_ms] + [
        runs[a]["cadence"]["whole_window_wave_tpot_ms"] for a in "DE"]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.barh(range(5), values, color=["#416b97", "#b56b2a", "#747a83", "#16867d", "#49a99e"], height=.6)
    ax.set_yticks(range(5), labels, fontproperties=font, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_xlabel("客户端 TPOT（ms/步，D32 → D288）", fontproperties=font, fontsize=11)
    ax.set_title("MiniMax TP4 · B16：对齐压缩投影后的低压对照", fontproperties=font, fontsize=16, pad=14)
    for i, value in enumerate(values):
        ax.text(value + .4, i, f"{value:.2f} ms", va="center", fontsize=11)
    ax.axvline(values[0], color="#416b97", linestyle="--", linewidth=1, alpha=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, alpha=.14)
    ax.set_axisbelow(True)
    fig.text(.025, .12, "同一 16 条真实 agent 输入，8.4K–12.1K token；提前 prefill，512 新 D token；warm 32，测 256 步。",
             fontproperties=font, fontsize=9)
    fig.text(.025, .075, "BF16 KV，Top-K 2048 / hot 4096；Full CUDA Graph + overlap；HBM 比例 0.94，自动定容，未手设总 token 上限。",
             fontproperties=font, fontsize=9)
    fig.text(.025, .03, "* C 的 KV 预算仍较大，输出一致性未验收。SGL 四臂完整输出两两一致；旧 producer KV，单次性能诊断，无显著性结论。",
             fontproperties=font, fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .17, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"minimax-tp4-marlin-b16.{suffix}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
