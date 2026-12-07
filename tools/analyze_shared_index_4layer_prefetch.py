"""Theoretical capacity and prefetch-hiding analysis for 4-layer shared-index MiniMax-M3.1-Flash.

Uses only repository-pinned A100 measurements (2026-11-24 wave profiling, 2026-11-27
B1 full-resident baseline, 2026-12-01 TP8 Marlin T0/T8/R8 calibration, and KV layout
budgets) to evaluate:
  1. Serialized PCIe H2D transfer hiding inside 4-layer shared-index groups
     (R-R-R-O, R-R-O-O, R-O-O-O, and miss-aware hybrid per-group policies).
  2. Closed-form critical miss-rate ceilings across batch sizes, compute speeds
     (BF16 vs Marlin), and effective H2D bandwidths.
  3. Exact GPU KV byte budgets and max concurrency (B_max) across context lengths,
     separating index-sharing savings from follower offloading.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.elastic_policy import profile_from_measurements


# Verified A100 constants from repo measurements / receipts:
NOV27_TP8_B1_FULL_RESIDENT_MS = 13.158504967577755  # STATUS.json native_oneunit_fixed_miss_20261127
NUM_LAYERS = 60
GROUP_SIZE = 4
NUM_GROUPS = NUM_LAYERS // GROUP_SIZE  # 15 groups
MAIN_BYTES_PER_TOK_PER_LAYER = 512     # 1 local KV head x 128 dim x 2 (K,V) x 2 B (BF16)
INDEX_BYTES_PER_TOK_PER_LAYER = 256    # 128 dim x 2 B (BF16 K-only)
HOT_TOKENS_PER_REQ = 4096
TP8_KV_BUDGET_BYTES = 43352326144      # results/minimax-fixed8-20261201/pressure-budget-r2.json
TP4_KV_BUDGET_BYTES = 12232687616      # results/pr14-a100-20261129/minimax-tp4-marlin-indexvmm24.json


def group_exposed_stall_us(
    transfer_times_us: list[float] | tuple[float, ...],
    compute_per_layer_us: float,
    *,
    slack_layers: float = 0.2,
) -> dict[str, Any]:
    """Compute exposed PCIe stall for trailing offloaded followers in one 4-layer group.

    Layer 0 of the 4-layer group is always resident and produces the shared Top-K
    for layers {0, 1, 2, 3}. The trailing ``n_off = len(transfer_times_us)`` layers
    (e.g. L3 for R-R-R-O; L2,L3 for R-R-O-O; L1,L2,L3 for R-O-O-O) execute their
    H2D miss fetches serialized on the copy engine while layers 0..(4-n_off+k-1) run.
    """
    n_off = len(transfer_times_us)
    if not 0 <= n_off <= GROUP_SIZE - 1:
        raise ValueError(f"trailing offloaded count must be in 0..{GROUP_SIZE - 1}, got {n_off}")
    if compute_per_layer_us <= 0:
        raise ValueError("compute_per_layer_us must be positive")
    if not 0.0 <= slack_layers < 1.0:
        raise ValueError("slack_layers must be in [0, 1)")

    finish = 0.0
    cum_stall = 0.0
    per_follower_stall: list[float] = []
    for k, t_xfer in enumerate(transfer_times_us):
        if t_xfer < 0:
            raise ValueError("transfer time cannot be negative")
        ahead_layers = (GROUP_SIZE - n_off) + k
        window_us = max(0.0, (ahead_layers - slack_layers) * compute_per_layer_us)
        finish += float(t_xfer)
        stall = max(0.0, finish - (window_us + cum_stall))
        cum_stall += stall
        per_follower_stall.append(stall)
    return {
        "n_off": n_off,
        "exposed_us": cum_stall,
        "per_follower_stall_us": per_follower_stall,
        "fully_hidden": cum_stall == 0.0,
    }


def critical_miss_ceiling(
    *,
    n_off: int,
    batch: int,
    compute_per_layer_us: float,
    h2d_gbps: float,
    fixed_us: float = 4.096,
    bytes_per_miss: int = 512,
    selected_rows: int = 2048,
    slack_layers: float = 0.2,
) -> dict[str, float]:
    """Closed-form maximum miss rate where serialized prefetch remains fully hidden."""
    if not 1 <= n_off <= GROUP_SIZE - 1:
        raise ValueError(f"n_off must be in 1..{GROUP_SIZE - 1}")
    # Zero stall requires k * t_xfer <= ((GROUP_SIZE - n_off + k - 1) - slack) * t_c
    # for all k in 1..n_off.
    ratios = [
        ((GROUP_SIZE - n_off + k - 1) - slack_layers) / k
        for k in range(1, n_off + 1)
    ]
    bottleneck_factor = min(ratios)
    cap_xfer_us = max(0.0, bottleneck_factor * compute_per_layer_us)
    payload_budget_us = max(0.0, cap_xfer_us - fixed_us)
    denom = float(batch) * float(selected_rows) * float(bytes_per_miss)
    max_miss = (payload_budget_us * h2d_gbps * 1e3) / denom if denom > 0 else 0.0
    return {
        "bottleneck_compute_factor": bottleneck_factor,
        "max_xfer_us_per_layer": cap_xfer_us,
        "critical_miss_rate": max(0.0, max_miss),
    }


def marlin_compute_us_per_layer(batch: int, t0_b32_ms: float, b1_ms: float = NOV27_TP8_B1_FULL_RESIDENT_MS) -> float:
    """Linear compute-per-layer fit between verified TP8 B1 and Marlin T0 B32."""
    if batch < 1:
        raise ValueError("batch must be >= 1")
    slope_ms = (t0_b32_ms - b1_ms) / 31.0
    step_ms = b1_ms + slope_ms * (batch - 1)
    return step_ms * 1000.0 / NUM_LAYERS


def kv_capacity_for_regime(
    *,
    budget_bytes: int,
    ctx_tokens: int,
    resident_main_layers: int,
    offloaded_main_layers: int,
    index_layers: int,
    hot_tokens: int = HOT_TOKENS_PER_REQ,
) -> dict[str, Any]:
    """Exact GPU KV bytes/request and B_max under a fixed per-rank physical KV budget."""
    if resident_main_layers + offloaded_main_layers != NUM_LAYERS:
        raise ValueError("main layers must sum to 60")
    effective_hot = min(ctx_tokens, hot_tokens)
    per_req_bytes = (
        ctx_tokens * resident_main_layers * MAIN_BYTES_PER_TOK_PER_LAYER
        + ctx_tokens * index_layers * INDEX_BYTES_PER_TOK_PER_LAYER
        + effective_hot * offloaded_main_layers * MAIN_BYTES_PER_TOK_PER_LAYER
    )
    b_max = budget_bytes // per_req_bytes
    return {
        "resident_main_layers": resident_main_layers,
        "offloaded_main_layers": offloaded_main_layers,
        "index_layers": index_layers,
        "per_req_bytes": per_req_bytes,
        "per_req_mib": per_req_bytes / (1024 * 1024),
        "b_max": b_max,
    }


def analyze(
    *,
    measurements_path: Path,
    fixed8_path: Path,
) -> dict[str, Any]:
    raw_m = json.loads(measurements_path.read_bytes())
    prof = profile_from_measurements(measurements_path)["minimax"]
    fixed_us = float(prof["fixed_us"])
    fitted_gbps = float(prof["h2d_gbps"])
    bytes_per_miss = int(prof["bytes_per_miss"])
    selected_rows = int(prof["selected_rows"])

    f8 = json.loads(fixed8_path.read_bytes())
    t0_b32_ms = float(f8["arms"]["T0"]["clocks"]["cuda"]["slowest_rank_step_ms"])
    t8_b32_ms = float(f8["arms"]["T8"]["clocks"]["cuda"]["slowest_rank_step_ms"])
    r8_b32_ms = float(f8["arms"]["R8"]["clocks"]["cuda"]["slowest_rank_step_ms"])
    marlin_slope_us_per_layer_per_req = ((t0_b32_ms - NOV27_TP8_B1_FULL_RESIDENT_MS) / 31.0) * 1000.0 / NUM_LAYERS
    marlin_intercept_us_per_layer = (NOV27_TP8_B1_FULL_RESIDENT_MS * 1000.0 / NUM_LAYERS) - marlin_slope_us_per_layer_per_req

    # 1. Replay the 3 measured waves in data/a100-hisparse-graph-and-c4-20261124.json
    wave_replays: list[dict[str, Any]] = []
    for w in raw_m["minimax"]["waves"]:
        batch = int(w["actual_batch"])
        miss_rates = [r["misses"] / r["lookups"] for r in w["miss_by_layer"]]
        swap_us = [float(t["fused_swap_kernel_us"]) for t in w["timing_by_layer"]]
        dec_us = [float(t["decoder_us"]) for t in w["timing_by_layer"]]
        comp_us = [d - s for d, s in zip(dec_us, swap_us, strict=True)]

        scenarios: dict[str, Any] = {}
        for scenario_name, comp_mode, bw_scale in (
            ("measured_comp_fitted_bw", "measured", 1.0),
            ("marlin_comp_fitted_bw", "marlin", 1.0),
            ("marlin_comp_pessimistic_8gbps", "marlin", fitted_gbps / 8.0),
        ):
            def _scaled_swap(val: float) -> float:
                return fixed_us + max(0.0, val - fixed_us) * bw_scale

            by_source: dict[str, Any] = {}
            for src_name, picker in (
                ("anchor_layer", lambda g: _scaled_swap(swap_us[GROUP_SIZE * g])),
                ("group_mean", lambda g: _scaled_swap(statistics.mean(swap_us[GROUP_SIZE * g : GROUP_SIZE * (g + 1)]))),
                ("group_max", lambda g: _scaled_swap(max(swap_us[GROUP_SIZE * g : GROUP_SIZE * (g + 1)]))),
            ):
                per_pattern: dict[str, Any] = {}
                for n_off, label in ((1, "R-R-R-O"), (2, "R-R-O-O"), (3, "R-O-O-O")):
                    total_exposed_us = 0.0
                    exposed_groups: list[int] = []
                    for g in range(NUM_GROUPS):
                        t_c = (
                            statistics.mean(comp_us[GROUP_SIZE * g : GROUP_SIZE * (g + 1)])
                            if comp_mode == "measured"
                            else marlin_compute_us_per_layer(batch, t0_b32_ms)
                        )
                        t_x = picker(g)
                        res = group_exposed_stall_us([t_x] * n_off, t_c, slack_layers=0.2)
                        total_exposed_us += res["exposed_us"]
                        if res["exposed_us"] > 0:
                            exposed_groups.append(g)
                    per_pattern[label] = {
                        "offloaded_layers": n_off * NUM_GROUPS,
                        "total_exposed_ms": total_exposed_us / 1000.0,
                        "exposed_group_count": len(exposed_groups),
                        "exposed_groups": exposed_groups,
                        "unhidden_no_prefetch_ms": sum(picker(g) * n_off for g in range(NUM_GROUPS)) / 1000.0,
                    }

                # Hybrid per-group selection: use R-R-O-O where zero-stall (or <=50 us), else R-R-R-O
                hyb_exposed_us = 0.0
                hyb_offloaded = 0
                hyb_dropped_to_1: list[int] = []
                for g in range(NUM_GROUPS):
                    t_c = (
                        statistics.mean(comp_us[GROUP_SIZE * g : GROUP_SIZE * (g + 1)])
                        if comp_mode == "measured"
                        else marlin_compute_us_per_layer(batch, t0_b32_ms)
                    )
                    t_x = picker(g)
                    r2 = group_exposed_stall_us([t_x, t_x], t_c, slack_layers=0.2)
                    if r2["exposed_us"] == 0.0:
                        hyb_offloaded += 2
                    else:
                        r1 = group_exposed_stall_us([t_x], t_c, slack_layers=0.2)
                        hyb_exposed_us += r1["exposed_us"]
                        hyb_offloaded += 1
                        hyb_dropped_to_1.append(g)
                per_pattern["hybrid_zero_stall"] = {
                    "offloaded_layers": hyb_offloaded,
                    "total_exposed_ms": hyb_exposed_us / 1000.0,
                    "groups_at_2_offloaded": NUM_GROUPS - len(hyb_dropped_to_1),
                    "groups_dropped_to_1": hyb_dropped_to_1,
                }
                by_source[src_name] = per_pattern
            scenarios[scenario_name] = by_source

        wave_replays.append(
            {
                "input_length_bin_ki": w["input_length_bin_ki"],
                "actual_batch": batch,
                "graph_envelope_median_ms": float(w["graph_envelope_median_ms"]),
                "miss_rate_summary": {
                    "min": min(miss_rates),
                    "median": statistics.median(miss_rates),
                    "mean": statistics.mean(miss_rates),
                    "p90": sorted(miss_rates)[54],
                    "max": max(miss_rates),
                },
                "measured_60L_totals_ms": {
                    "sum_swap": sum(swap_us) / 1000.0,
                    "sum_compute_only": sum(comp_us) / 1000.0,
                    "sum_decoder": sum(dec_us) / 1000.0,
                },
                "marlin_compute_us_per_layer_at_B": marlin_compute_us_per_layer(batch, t0_b32_ms),
                "scenarios": scenarios,
            }
        )

    # 2. Closed-form critical miss-rate ceilings across B and bandwidths (Marlin compute)
    ceilings: list[dict[str, Any]] = []
    for batch in (16, 32, 48, 64, 86):
        t_c = marlin_compute_us_per_layer(batch, t0_b32_ms)
        row: dict[str, Any] = {"batch": batch, "marlin_compute_us_per_layer": t_c, "by_bw_gbps": {}}
        for bw in (8.0, round(fitted_gbps, 3), 14.3):
            row["by_bw_gbps"][str(bw)] = {
                label: critical_miss_ceiling(
                    n_off=n_off,
                    batch=batch,
                    compute_per_layer_us=t_c,
                    h2d_gbps=bw,
                    fixed_us=fixed_us,
                    bytes_per_miss=bytes_per_miss,
                    selected_rows=selected_rows,
                    slack_layers=0.2,
                )
                for n_off, label in ((1, "R-R-R-O"), (2, "R-R-O-O"), (3, "R-O-O-O"))
            }
        ceilings.append(row)

    # Asymptotic B -> infinity ceilings
    asymp = {}
    for bw in (8.0, round(fitted_gbps, 3), 14.3):
        asymp[str(bw)] = {
            label: (
                min(((GROUP_SIZE - n_off + k - 1) - 0.2) / k for k in range(1, n_off + 1))
                * marlin_slope_us_per_layer_per_req
                * bw
                * 1e3
                / (selected_rows * bytes_per_miss)
            )
            for n_off, label in ((1, "R-R-R-O"), (2, "R-R-O-O"), (3, "R-O-O-O"))
        }

    # 3. Exact GPU KV capacity and concurrency gains (TP8 & TP4)
    capacity_tables: dict[str, Any] = {}
    for arch_label, budget_bytes in (("TP8_43_35GiB", TP8_KV_BUDGET_BYTES), ("TP4_12_23GiB", TP4_KV_BUDGET_BYTES)):
        by_ctx: dict[str, Any] = {}
        for ctx in (16384, 28672, 32768, 65536):
            curr = kv_capacity_for_regime(
                budget_bytes=budget_bytes,
                ctx_tokens=ctx,
                resident_main_layers=60,
                offloaded_main_layers=0,
                index_layers=60,
            )
            shared_res = kv_capacity_for_regime(
                budget_bytes=budget_bytes,
                ctx_tokens=ctx,
                resident_main_layers=60,
                offloaded_main_layers=0,
                index_layers=15,
            )
            regimes: dict[str, Any] = {
                "curr_all_res_R60_I60": curr,
                "shared_all_res_R60_I15": shared_res,
            }
            for name, r_main, o_main in (
                ("R-R-R-O_R45_O15_I15", 45, 15),
                ("hybrid_R34_O26_I15", 34, 26),
                ("R-R-O-O_R30_O30_I15", 30, 30),
                ("R-O-O-O_R15_O45_I15", 15, 45),
                ("O-O-O-O_R0_O60_I15", 0, 60),
            ):
                cap = kv_capacity_for_regime(
                    budget_bytes=budget_bytes,
                    ctx_tokens=ctx,
                    resident_main_layers=r_main,
                    offloaded_main_layers=o_main,
                    index_layers=15,
                )
                cap["vs_curr_all_res_ratio"] = cap["b_max"] / curr["b_max"]
                cap["vs_shared_all_res_ratio"] = cap["b_max"] / shared_res["b_max"]
                if arch_label == "TP8_43_35GiB" and ctx in (28672, 32768):
                    b_val = cap["b_max"]
                    t_base_ms = (marlin_compute_us_per_layer(b_val, t0_b32_ms) * NUM_LAYERS) / 1000.0
                    # Evaluate exposed transfer stall using 16-32Ki wave layer miss rates at B_max
                    wave_16_32 = raw_m["minimax"]["waves"][1]
                    miss_16_32 = [r["misses"] / r["lookups"] for r in wave_16_32["miss_by_layer"]]
                    t_c_b = marlin_compute_us_per_layer(b_val, t0_b32_ms)
                    exposed_fitted_ms = 0.0
                    exposed_8g_ms = 0.0
                    if o_main in (15, 30, 45):
                        n_off = o_main // NUM_GROUPS
                        for g in range(NUM_GROUPS):
                            m_g = miss_16_32[GROUP_SIZE * g]
                            tx_f = fixed_us + b_val * selected_rows * m_g * bytes_per_miss / (fitted_gbps * 1e3)
                            tx_8 = fixed_us + b_val * selected_rows * m_g * bytes_per_miss / (8.0 * 1e3)
                            exposed_fitted_ms += group_exposed_stall_us([tx_f] * n_off, t_c_b)["exposed_us"] / 1000.0
                            exposed_8g_ms += group_exposed_stall_us([tx_8] * n_off, t_c_b)["exposed_us"] / 1000.0
                    elif o_main == 26:
                        # Worst 4 groups (groups 5, 6, 7, 12 from 16-32Ki anchor miss) drop to 1 offloaded
                        ranked_g = sorted(range(NUM_GROUPS), key=lambda g: miss_16_32[GROUP_SIZE * g], reverse=True)
                        drop_set = set(ranked_g[:4])
                        for g in range(NUM_GROUPS):
                            n_off = 1 if g in drop_set else 2
                            m_g = miss_16_32[GROUP_SIZE * g]
                            tx_f = fixed_us + b_val * selected_rows * m_g * bytes_per_miss / (fitted_gbps * 1e3)
                            tx_8 = fixed_us + b_val * selected_rows * m_g * bytes_per_miss / (8.0 * 1e3)
                            exposed_fitted_ms += group_exposed_stall_us([tx_f] * n_off, t_c_b)["exposed_us"] / 1000.0
                            exposed_8g_ms += group_exposed_stall_us([tx_8] * n_off, t_c_b)["exposed_us"] / 1000.0
                    cap["modeled_tp8_at_bmax"] = {
                        "compute_base_ms": t_base_ms,
                        "exposed_prefetch_stall_fitted_bw_ms": exposed_fitted_ms if o_main != 60 else None,
                        "exposed_prefetch_stall_8gbps_ms": exposed_8g_ms if o_main != 60 else None,
                        "modeled_step_ms_fitted_bw": (t_base_ms + exposed_fitted_ms) if o_main != 60 else None,
                        "modeled_tokens_per_s_fitted_bw": (
                            (b_val * 1000.0 / (t_base_ms + exposed_fitted_ms)) if o_main != 60 else None
                        ),
                    }
                regimes[name] = cap
            by_ctx[str(ctx)] = regimes
        capacity_tables[arch_label] = by_ctx

    return {
        "schema": "minimax-4layer-shared-index-prefetch-theory-v1",
        "scope": "Theoretical and measurement-grounded capacity/hiding model; not a measured 4-layer shared-index GPU execution.",
        "inputs": {
            "measurements_file": str(measurements_path.relative_to(REPO_ROOT).as_posix()),
            "fixed8_file": str(fixed8_path.relative_to(REPO_ROOT).as_posix()),
            "fitted_swap_fixed_us": fixed_us,
            "fitted_h2d_gbps": fitted_gbps,
            "bytes_per_miss": bytes_per_miss,
            "selected_rows": selected_rows,
            "nov27_tp8_b1_full_resident_ms": NOV27_TP8_B1_FULL_RESIDENT_MS,
            "dec01_tp8_b32_marlin_t0_ms": t0_b32_ms,
            "dec01_tp8_b32_marlin_t8_ms": t8_b32_ms,
            "dec01_tp8_b32_marlin_r8_ms": r8_b32_ms,
            "marlin_linear_compute_model": {
                "intercept_us_per_layer": marlin_intercept_us_per_layer,
                "slope_us_per_layer_per_req": marlin_slope_us_per_layer_per_req,
            },
        },
        "wave_replays": wave_replays,
        "critical_miss_ceilings": ceilings,
        "asymptotic_b_inf_miss_ceilings": asymp,
        "capacity_and_concurrency": capacity_tables,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--measurements",
        type=Path,
        default=REPO_ROOT / "data/a100-hisparse-graph-and-c4-20261124.json",
    )
    parser.add_argument(
        "--fixed8",
        type=Path,
        default=REPO_ROOT / "results/minimax-fixed8-20261201/fixed8-calibration.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results/minimax-fixed8-20261201/shared-index-4layer-prefetch-theory.json",
    )
    args = parser.parse_args()
    result = analyze(measurements_path=args.measurements, fixed8_path=args.fixed8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
