"""Reject impossible MiniMax BF16 long-wave plans before any model loads."""

import argparse
import json
from pathlib import Path

from benchmarks.minimax_wave_capacity import audit as audit_measured


PAGE_ROWS = 128
LAYERS = 60
MAIN_BYTES_PER_LAYER_ROW = 512
INDEX_BYTES_PER_ROW = 256 * LAYERS
PADDED_HOT_ROWS_PER_REQUEST = 4096 + PAGE_ROWS


def preflight(lengths, *, tp, offloaded_layers, gpu_budget_bytes, host_budget_bytes,
              decode_steps=512, native_capacities=None):
    """Prove necessary byte bounds for the minimum verified per-rank budgets.

    Only the pinned MiniMax one-local-KV-head and BF16 K-only index geometry is
    covered. The same physical row widths apply on TP4 and TP8.
    """
    if (type(tp) is not int or tp not in (4, 8) or not lengths
            or any(type(n) is not int or n <= 0 for n in lengths)):
        raise ValueError("expected TP4/TP8 and positive sealed input lengths")
    if (type(offloaded_layers) is not int or not 0 <= offloaded_layers <= LAYERS
            or type(decode_steps) is not int or decode_steps < 1
            or type(gpu_budget_bytes) is not int or gpu_budget_bytes <= 0
            or type(host_budget_bytes) is not int or host_budget_bytes < 0):
        raise ValueError("invalid frozen geometry or per-rank byte budget")
    if native_capacities is not None and offloaded_layers != LAYERS:
        raise ValueError("native HiSparse capacities apply to the all-offloaded arm")

    def rounded(rows):
        return -(-rows // PAGE_ROWS) * PAGE_ROWS

    prompt_rows = sum(rounded(n) for n in lengths)
    # D growth counts cached rows beyond the imported prompt.
    final_rows = sum(rounded(n + decode_steps) for n in lengths)
    resident_layers = LAYERS - offloaded_layers
    rounded_final = [rounded(n + decode_steps) for n in lengths]
    hot_rows = sum(rows if rows < 4096 else PADDED_HOT_ROWS_PER_REQUEST
                   for rows in rounded_final) if offloaded_layers else 0
    index_bytes = (final_rows + PAGE_ROWS) * INDEX_BYTES_PER_ROW
    resident_bytes = (final_rows + PAGE_ROWS) * MAIN_BYTES_PER_LAYER_ROW * resident_layers
    hot_bytes = (hot_rows + PAGE_ROWS) * MAIN_BYTES_PER_LAYER_ROW * offloaded_layers
    total = index_bytes + resident_bytes + hot_bytes
    # The pinned native/file receiver keeps a host slot for every prompt and
    # D growth row; its configured host geometry holds all 60 layers.
    host_bytes = final_rows * MAIN_BYTES_PER_LAYER_ROW * LAYERS if offloaded_layers else 0
    reasons = []
    if total > gpu_budget_bytes:
        reasons.append("full-wave index, resident main and hot GPU byte floor exceeds budget")
    if host_bytes > host_budget_bytes:
        reasons.append("full-wave host row capacity at pinned 60-layer footprint exceeds budget")

    native = None
    if native_capacities is not None:
        native = audit_measured(
            native_capacities, [{"length": n} for n in lengths], "B", tp, None,
            output_tokens=decode_steps + 1, page_rows=PAGE_ROWS,
            hot_rows_per_request=PADDED_HOT_ROWS_PER_REQUEST,
        )
        if native["status"] == "impossible":
            reasons.append(native["reason"])
    return {
        "schema": "minimax-long-wave-preflight-v1",
        "status": "impossible" if reasons else "not_proven",
        "reasons": reasons,
        "tp": tp, "batch": len(lengths), "decode_growth_rows_per_request": decode_steps,
        "offloaded_layers": offloaded_layers,
        "prompt_rows": prompt_rows, "full_wave_rows": final_rows, "hot_rows": hot_rows,
        "gpu_bytes_per_rank": {
            "minimum_index": index_bytes, "minimum_resident_main": resident_bytes,
            "minimum_hot_main": hot_bytes, "minimum_total": total, "budget": gpu_budget_bytes,
        },
        "host_bytes_per_rank": {"minimum": host_bytes, "budget": host_budget_bytes},
        "native_capacity_check": native,
        "full_admission_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", type=Path, help="JSON list of sealed prompt lengths only")
    parser.add_argument("--tp", type=int, choices=(4, 8), required=True)
    parser.add_argument("--offloaded-layers", type=int, required=True)
    parser.add_argument("--gpu-budget-bytes", type=int, required=True)
    parser.add_argument("--host-budget-bytes", type=int, required=True)
    parser.add_argument("--decode-steps", type=int, default=512)
    parser.add_argument("--native-capacities", type=Path, help="verified native capacity JSON, optional")
    args = parser.parse_args()
    result = preflight(json.loads(args.lengths.read_bytes()), tp=args.tp,
                       offloaded_layers=args.offloaded_layers, gpu_budget_bytes=args.gpu_budget_bytes,
                       host_budget_bytes=args.host_budget_bytes, decode_steps=args.decode_steps,
                       native_capacities=None if args.native_capacities is None else
                       json.loads(args.native_capacities.read_bytes()))
    print(json.dumps(result, indent=2))
    return 1 if result["status"] == "impossible" else 0


if __name__ == "__main__":
    raise SystemExit(main())
