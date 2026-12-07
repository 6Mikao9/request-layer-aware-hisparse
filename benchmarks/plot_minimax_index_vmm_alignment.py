"""Plot public TP4 B24 latency, residency and physical GPU KV receipts."""

import argparse
import json
import math
from pathlib import Path


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "results/pr14-a100-20261129"
OUTPUT_NAME = "minimax-tp4-index-vmm-alignment"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sglang(path, expected):
    runs = _read(path)["runs"]
    arms = {run["arm"]: run for run in runs}
    if set(arms) != set(expected) or len(runs) != len(expected):
        raise ValueError(f"{path.name}: expected one run per arm in {expected}")
    return arms


def _budget(rows, field):
    values = {row[field] for row in rows}
    if len(rows) != 4 or len(values) != 1:
        raise ValueError("expected four equal per-rank physical KV budgets")
    value = values.pop()
    if type(value) is not int or value <= 0:
        raise ValueError("invalid physical KV budget")
    return value / 2**30


def _placement(run):
    placement = run["placement"]
    if placement["complete_through"] != 512:
        raise ValueError("expected 512 steps of D/E placement evidence")
    levels = [placement["first_decode_state"]["offloaded_units"]]
    for state in placement["committed_changes"]:
        layers = state["offloaded_units"]
        if layers != levels[-1]:
            levels.append(layers)
    if levels == [0]:
        return "全程常驻"
    counts = "→".join(map(str, levels))
    return f"卸载 {counts} 层"


def load_rows(root):
    old = _sglang(root / "minimax-tp4-marlin-abde24.json", "ABDE")
    new = _sglang(root / "minimax-tp4-marlin-indexvmm24.json", "DE")
    identity = old["A"]
    for run in (*old.values(), *new.values()):
        if ((run["tp"], run["batch"], run["requested_projection_backend"]) != (4, 24, "marlin")
                or any(run[key] != identity[key] for key in (
                    "wave_identity", "ordered_input_identity", "marlin_extension_sha256"))
                or (run["cadence"]["warm"], run["cadence"]["steps"]) != (32, 256)
                or run["graph"]["decode_outputs_per_request"] != 512):
            raise ValueError("SGLang runs differ in B24 cohort, backend or decode window")
    if any(row.get("physical_pool_scope") != "joint_main_and_index_vmm"
           for run in new.values() for row in run["capacity_at_release"]):
        raise ValueError("expected new D/E receipts from joint main/index VMM")

    control = _read(root / "minimax-tp4-c24-auto-native.json")
    c = control["result"]
    client = c["client"]
    if ((c["tp"], c["batch"]) != (4, 24)
            or (client["start_frontier_d_ordinal"], client["end_frontier_d_ordinal"]) != (32, 288)
            or c["graph"]["per_request_d_tokens"] != 512):
        raise ValueError("invalid native C24 decode window")
    mixed = c["placement"]["first_snapshot_with_mixed_prompt_before_d_ordinal"]
    c_state = f"mixed 快照 D{mixed}" if mixed is not None else "未观测到 mixed"

    def row(label, run, state, color):
        return (label, run["cadence"]["whole_window_wave_tpot_ms"],
                _budget(run["capacity_at_release"], "device_main_and_index_bytes"), state, color)

    rows = [
        row("SGLang 全驻留", old["A"], "全程常驻", "#416b97"),
        row("原生 HiSparse", old["B"], "原生全层热池", "#b56b2a"),
        ("vLLM Hybrid", client["mean_wave_tpot_ms"],
         _budget(control["actual_storage"], "gpu_kv_storage_bytes"), c_state, "#747a83"),
        row("性能版 · 修正前", old["D"], _placement(old["D"]), "#91bcb1"),
        row("性能版 · 修正后", new["D"], _placement(new["D"]), "#16867d"),
        row("平滑版 · 修正前", old["E"], _placement(old["E"]), "#a9a8ca"),
        row("平滑版 · 修正后", new["E"], _placement(new["E"]), "#64559a"),
    ]
    if any(type(value) not in (float, int) or not math.isfinite(value) or value <= 0
           for _, value, _, _, _ in rows):
        raise ValueError("invalid client TPOT")
    return rows


def draw(rows, root, font_path=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    candidates = (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
    )
    path = font_path or next((p for p in candidates if p.is_file()), None)
    if path is None or not path.is_file():
        raise ValueError("需通过 --font 指定可显示中文的字体文件")
    font = FontProperties(fname=str(path))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.8), sharey=True)
    fig.subplots_adjust(left=.23, right=.96, bottom=.23, top=.80, wspace=.20)
    fig.suptitle("MiniMax TP4 B24 · 索引物理池修正前后的速度与容量",
                 x=.04, y=.96, ha="left", fontproperties=font, fontsize=19)
    fig.text(.04, .878, "同一批有序输入 · 客户端 D32→D288 · 0.94 自动定容",
             fontproperties=font, fontsize=10, color="#4b5360")

    positions = list(range(len(rows)))
    colors = [item[4] for item in rows]
    for ax, column, digits, title in zip(
        axes, (1, 2), (2, 3), ("波次 TPOT（ms/步）", "每卡实际 GPU KV 预算（GiB）"),
        strict=True,
    ):
        values = [item[column] for item in rows]
        ax.barh(positions, values, color=colors, height=.59)
        ax.set_xlim(0, max(values) * 1.19)
        ax.set_title(title, fontproperties=font, loc="left", fontsize=13, pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.18, linewidth=.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a0a6b0")
        ax.tick_params(axis="both", length=0, labelsize=9)
        for position, value in zip(positions, values, strict=True):
            ax.annotate(f"{value:.{digits}f}", (value, position), xytext=(5, 0),
                        textcoords="offset points", va="center", color="#222935", fontsize=9)
    axes[0].set_yticks(positions, [f"{name}  ·  {state}" for name, _, _, state, _ in rows],
                      fontproperties=font, fontsize=10)
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", labelleft=False)
    footer = [
        "TP4 · SGLang 四臂统一 Marlin · BF16 KV · Graph＋overlap · 虚拟 PD · 每请求 512 个新 D token",
        "C 标注首次观测到的 mixed prompt 快照。预算含主 KV／索引；联合 VMM 计入已分配但未映射的物理块。",
        "单次性能诊断；独立续写精度未验收。",
    ]
    for i, line in enumerate(footer):
        fig.text(.04, .151 - i*.039, line, fontproperties=font, fontsize=9, color="#4b5360")
    for extension in ("png", "pdf"):
        fig.savefig(root / f"{OUTPUT_NAME}.{extension}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--font", type=Path, help="Chinese font file for plot labels")
    args = parser.parse_args()
    draw(load_rows(args.results_dir), args.results_dir, args.font)


if __name__ == "__main__":
    main()
