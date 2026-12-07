"""CPU capacity and capsule-storage checks for exact TP8 MiniMax long waves."""

import argparse
import json
from pathlib import Path

from benchmarks.minimax_long_wave_preflight import (
    INDEX_BYTES_PER_ROW, LAYERS, MAIN_BYTES_PER_LAYER_ROW, PAGE_ROWS, preflight,
)

TP = 8
BATCH = 32
SUPPORTED_BATCHES = (32, 48)
DECODE_STEPS = 512
PROMPT_MIN = 16 * 1024
PROMPT_MAX = 32 * 1024
MAIN_ROW_BYTES = LAYERS * MAIN_BYTES_PER_LAYER_ROW
CAPSULE_ROW_BYTES = MAIN_ROW_BYTES + INDEX_BYTES_PER_ROW


def align(rows):
    return -(-rows // PAGE_ROWS) * PAGE_ROWS


def minimum_native_b_pool(final_rows, padded_hot_rows, host_ratio):
    """Necessary floor for stock allocation: logical size = physical size × ratio."""
    physical = align(max(padded_hot_rows, -(-final_rows // host_ratio)))
    logical = physical * host_ratio
    return dict(physical_main_rows=physical, logical_index_rows=logical,
                gpu_payload_bytes=(physical + PAGE_ROWS) * MAIN_ROW_BYTES + (logical + PAGE_ROWS) * INDEX_BYTES_PER_ROW,
                host_payload_floor_bytes=logical * MAIN_ROW_BYTES)


def native_capacity_receipts(artifact, *, batch, host_ratio):
    if (artifact.get("arm"), artifact.get("tp_size"), artifact.get("batch")) != ("B", TP, batch):
        raise ValueError("expected a measured native TP8 B summary for the requested batch")
    rows = artifact["capacity_at_release"]
    if len(rows) != TP or any(
        (row.get("page_size"), row.get("effective_host_ratio")) != (PAGE_ROWS, host_ratio)
        for row in rows
    ):
        raise ValueError("native B summary page size or host ratio differs from the plan")
    return rows


def readiness(lengths, *, gpu_decode_bytes, gpu_p_bytes, host_budget_bytes, host_ratio, d_levels=(),
              measured_native=None, disk_free_bytes=None, batch=BATCH):
    if (batch not in SUPPORTED_BATCHES or not isinstance(lengths, list) or len(lengths) != batch
            or any(type(n) is not int or not PROMPT_MIN <= n <= PROMPT_MAX for n in lengths)):
        raise ValueError(f"TP8 readiness requires exactly {batch} sealed prompts of 16–32 Ki tokens for B32 or B48")
    if any(type(n) is not int or n <= 0 for n in (gpu_decode_bytes, gpu_p_bytes, host_budget_bytes, host_ratio)):
        raise ValueError("positive P/D GPU bytes, host bytes, and host ratio are required")
    if disk_free_bytes is not None and (type(disk_free_bytes) is not int or disk_free_bytes < 0):
        raise ValueError("invalid capsule disk space")
    if any(type(count) is not int or not 0 <= count <= LAYERS for count in d_levels):
        raise ValueError("invalid fixed D offloaded layer count")
    if measured_native is not None and (not isinstance(measured_native, list) or len(measured_native) != TP):
        raise ValueError("native capacities must contain eight ordered rank receipts")

    min_caps = None
    if measured_native is not None:
        fields = ("logical_capacity_rows", "host_capacity_rows", "active_hot_rows", "device_main_and_index_bytes")
        if any(type(row.get(key)) is not int or row[key] <= 0 for row in measured_native for key in fields):
            raise ValueError("incomplete native B rank capacity receipts")
        min_caps = {key: min(row[key] for row in measured_native) for key in fields}
    native_caps = None if min_caps is None else dict(
        logical_capacity_rows=min_caps["logical_capacity_rows"], host_capacity_rows=min_caps["host_capacity_rows"],
        hot_capacity_rows=min_caps["active_hot_rows"],
    )
    b = preflight(lengths, tp=TP, offloaded_layers=LAYERS,
                  gpu_budget_bytes=gpu_decode_bytes + PAGE_ROWS * CAPSULE_ROW_BYTES,
                  host_budget_bytes=host_budget_bytes, native_capacities=native_caps)
    b_stock = minimum_native_b_pool(b["full_wave_rows"], b["hot_rows"], host_ratio)
    # The byte-profile hook caps admitted model-row payload. Guard pages are
    # physical allocation overhead, tracked separately on the native receipts.
    b_nominal = b_stock["physical_main_rows"] * MAIN_ROW_BYTES + b_stock["logical_index_rows"] * INDEX_BYTES_PER_ROW
    if b_nominal > gpu_decode_bytes:
        b["reasons"].append("stock native ratio requires more profiled GPU payload than the fixed decode target")
    if b_stock["host_payload_floor_bytes"] > host_budget_bytes:
        b["reasons"].append("stock native ratio requires more pinned host payload than the host budget")
    if b["reasons"]:
        b["status"] = "impossible"

    prompt_tokens = sum(lengths)
    capsule_bytes = TP * prompt_tokens * CAPSULE_ROW_BYTES
    full_resident = (b["full_wave_rows"] + PAGE_ROWS) * CAPSULE_ROW_BYTES
    single_request = (align(max(lengths) + DECODE_STEPS) + PAGE_ROWS) * CAPSULE_ROW_BYTES
    disk_possible = disk_free_bytes is None or capsule_bytes <= disk_free_bytes
    return dict(
        schema="minimax-tp8-long-readiness-v1", batch=batch, tp=TP, decode_steps=DECODE_STEPS,
        prompt_token_min=min(lengths), prompt_token_max=max(lengths), prompt_token_total=prompt_tokens,
        p_capsule=dict(native_tp_required=TP, payload_bytes=capsule_bytes, disk_free_bytes=disk_free_bytes,
                       disk_payload_fits=disk_possible if disk_free_bytes is not None else None,
                       includes_metadata_and_filesystem_overhead=False, p_gpu_bytes_per_rank=gpu_p_bytes,
                       full_wave_resident_bytes_per_rank=full_resident,
                       longest_request_bytes_per_rank=single_request,
                       full_wave_resident_fits=full_resident <= gpu_p_bytes,
                       single_request_fits=single_request <= gpu_p_bytes),
        fixed_decode_profile_target_bytes=gpu_decode_bytes,
        native_b=b, native_b_stock_floor=b_stock | {"profiled_payload_bytes": b_nominal},
        measured_native_b_minima=min_caps,
        d_fixed_level_floors=[preflight(lengths, tp=TP, offloaded_layers=count,
                                       gpu_budget_bytes=gpu_decode_bytes, host_budget_bytes=host_budget_bytes)
                              for count in d_levels],
        gpu_inference_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", type=Path, help="JSON array of the ordered sealed input lengths")
    parser.add_argument("--batch", type=int, choices=SUPPORTED_BATCHES, default=BATCH)
    for flag in ("gpu-decode-bytes", "gpu-p-bytes", "host-budget-bytes", "host-ratio"):
        parser.add_argument("--" + flag, type=int, required=True)
    parser.add_argument("--d-offloaded", type=int, action="append", default=[])
    parser.add_argument("--disk-free-bytes", type=int)
    parser.add_argument("--native-b-summary", type=Path, help="existing measured TP8 B wave summary")
    args = parser.parse_args()
    measured = None
    if args.native_b_summary:
        artifact = json.loads(args.native_b_summary.read_bytes())
        measured = native_capacity_receipts(artifact, batch=args.batch, host_ratio=args.host_ratio)
    result = readiness(json.loads(args.lengths.read_bytes()), gpu_decode_bytes=args.gpu_decode_bytes,
                       gpu_p_bytes=args.gpu_p_bytes, host_budget_bytes=args.host_budget_bytes,
                       host_ratio=args.host_ratio, d_levels=args.d_offloaded, measured_native=measured,
                       disk_free_bytes=args.disk_free_bytes, batch=args.batch)
    print(json.dumps(result, indent=2))
    p = result["p_capsule"]
    return int(result["native_b"]["status"] == "impossible" or not p["single_request_fits"]
               or p["disk_payload_fits"] is False or any(x["status"] == "impossible" for x in result["d_fixed_level_floors"]))


if __name__ == "__main__":
    raise SystemExit(main())
