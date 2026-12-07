"""Fail-fast row and main-KV capacity checks for a sealed MiniMax decode wave."""

import json
import math
from pathlib import Path


BOUND_EVENT = "hisparse_elastic_bound"


def _bound_receipts(worker_log, tp_size):
    if isinstance(worker_log, Path):
        try:
            with worker_log.open(encoding="utf-8", errors="replace") as log:
                return _bound_receipts(log, tp_size)
        except OSError as error:
            return {}, [f"cannot read elastic worker log: {error}"]
    if worker_log is None:
        worker_log = ()
    elif isinstance(worker_log, str):
        worker_log = worker_log.splitlines()

    receipts, errors = {}, []
    for line_number, line in enumerate(worker_log, 1):
        if BOUND_EVENT not in line:
            continue
        try:
            receipt = json.loads(line[line.index("{"):])
        except ValueError:
            errors.append(f"malformed elastic bound receipt on log line {line_number}")
            continue
        if not isinstance(receipt, dict) or receipt.get("event") != BOUND_EVENT:
            continue
        rank = receipt.get("rank")
        if type(rank) is not int or not 0 <= rank < tp_size:
            errors.append(f"invalid elastic bound rank on log line {line_number}")
        elif rank in receipts:
            errors.append(f"duplicate elastic bound receipt for rank {rank}")
        else:
            receipts[rank] = receipt
    missing = sorted(set(range(tp_size)) - receipts.keys())
    if missing:
        errors.append(f"missing elastic bound receipts for ranks {missing}")
    return receipts, errors


def _rank_bound(rank, receipt, arm, tp_size, prompt_rows, final_rows):
    if (receipt["model"], receipt["mode"], receipt["tp_size"]) != (
            "minimax_m3", {"D": "steady", "E": "smooth"}[arm], tp_size):
        raise ValueError("wrong bound model, mode or TP size")
    config = receipt["resolved_config"]
    controller = config["controller"]
    low, high = controller["min_level"], controller["max_level"]
    groups = config["layers"]["eviction_order"]
    if (type(low) is not int or type(high) is not int or not isinstance(groups, list)
            or not 0 <= low <= high <= len(groups)):
        raise ValueError("invalid resolved controller level range")
    levels = {}
    for row in receipt["levels"]:
        level, rate = row["level"], row["bytes_per_token"]
        if (type(level) is not int or not 0 <= level <= len(groups) or level in levels
                or type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0):
            raise ValueError("invalid or duplicate elastic level geometry")
        levels[level] = rate
    if any(level not in levels for level in range(low, high + 1)):
        raise ValueError("missing permitted elastic level geometry")
    chunk_bytes, chunks = receipt["chunk_bytes"], receipt["physical_chunks"]
    if any(type(value) is not int or value <= 0 for value in (chunk_bytes, chunks)):
        raise ValueError("invalid physical chunk budget")
    best = min(range(low, high + 1), key=levels.__getitem__)
    # The receipt rounds its rates. Flooring stays optimistic even for a
    # non-integral rate; MiniMax BF16 resident main K and V rows are integral.
    rate = math.floor(levels[best])
    scope = receipt.get("physical_pool_scope", "main_only")
    if scope not in ("main_only", "main_and_index"):
        raise ValueError("unknown elastic physical pool scope")
    # Legacy field names retain 'main'; scope is mandatory on new receipts
    # because ALWAYS index buffers now contribute to bytes_per_token too.
    return dict(rank=rank, min_level=low, max_level=high, minimum_bytes_level=best,
                physical_pool_scope=scope,
                minimum_main_bytes_per_token=rate, chunk_bytes=chunk_bytes,
                physical_chunks=chunks, physical_main_budget_bytes=chunk_bytes * chunks,
                minimum_prompt_main_bytes=rate * prompt_rows,
                minimum_full_wave_main_bytes=rate * final_rows)


def _positive_int(value):
    return value if type(value) is int and value > 0 else None


def audit(info, entries, arm, tp_size, worker_log, output_tokens=513, *, page_rows=None,
          logical_capacity_rows=None, host_capacity_rows=None, hot_capacity_rows=None,
          hot_rows_per_request=None):
    """Report guaranteed capacity failures before the HTTP wave is sent."""
    if (arm not in ("A", "B", "D", "E") or tp_size not in (4, 8)
            or type(output_tokens) is not int or output_tokens < 2):
        raise ValueError("invalid MiniMax arm, TP size or output budget")
    lengths = [entry["length"] for entry in entries]
    if not lengths or any(type(length) is not int or length <= 0 for length in lengths):
        raise ValueError("invalid sealed MiniMax wave lengths")
    growth = output_tokens - 1  # Only D steps allocate beyond the imported P prompt.
    capacity = _positive_int(info.get("max_total_num_tokens"))
    result = dict(status="not_proven", arm=arm, tp_size=tp_size, batch=len(lengths),
                  output_tokens=output_tokens, decode_growth_rows_per_request=growth,
                  prompt_tokens=sum(lengths),
                  server_info_max_total_num_tokens=capacity)
    reported_page = info.get("page_size")
    if page_rows is None:
        page_rows = reported_page
    if (_positive_int(page_rows) is None or reported_page is not None
            and (_positive_int(reported_page) is None or reported_page != page_rows)):
        return dict(result, reason="missing or conflicting MiniMax page size",
                    requested_page_rows=page_rows, server_info_page_rows=reported_page)
    prompt_rows = sum((length + page_rows - 1) // page_rows * page_rows for length in lengths)
    final_rows = sum((length + growth + page_rows - 1) // page_rows * page_rows for length in lengths)
    result.update(page_rows=page_rows, prompt_rows=prompt_rows, full_wave_rows=final_rows)

    if arm == "A":
        if capacity is None:
            return dict(result, reason="native server did not report a positive fixed row capacity")
        if prompt_rows > capacity:
            return dict(result, status="impossible", reason="native capacity cannot hold all paged prompts")
        if final_rows > capacity:
            return dict(result, status="impossible", reason="native capacity cannot hold the paged full-wave decode")
        return dict(result, status="feasible", reason="paged wave fits the reported fixed row capacity")

    if arm == "B":
        measured = dict(logical_capacity_rows=logical_capacity_rows, host_capacity_rows=host_capacity_rows,
                        hot_capacity_rows=hot_capacity_rows, hot_rows_per_request=hot_rows_per_request)
        measured = {name: _positive_int(info.get(name) if value is None else value)
                    for name, value in measured.items()}
        result.update(measured)
        # max_total_num_tokens describes the physical main pool on native HiSparse.
        # The enlarged logical/index pool and the host allocator each bind the wave.
        for field in ("logical_capacity_rows", "host_capacity_rows"):
            available = measured[field]
            if available is not None and final_rows > available:
                stage = "paged prompts" if prompt_rows > available else "paged full-wave decode"
                return dict(result, status="impossible", reason=f"{field} cannot hold {stage}")
        hot_capacity = measured["hot_capacity_rows"]
        hot_per_request = measured["hot_rows_per_request"]
        if hot_capacity is not None and hot_per_request is not None:
            result["required_hot_rows"] = hot_per_request * len(lengths)
            if result["required_hot_rows"] > hot_capacity:
                return dict(result, status="impossible", reason="physical HiSparse hot pool cannot hold the full batch")
        if None in measured.values():
            return dict(result, reason="native HiSparse logical, host or physical hot capacity is unverified")
        return dict(result, status="feasible", reason="paged wave fits the measured logical, host and physical hot capacities")

    receipts, errors = _bound_receipts(worker_log, tp_size)
    ranks = []
    for rank, receipt in sorted(receipts.items()):
        try:
            ranks.append(_rank_bound(rank, receipt, arm, tp_size, prompt_rows, final_rows))
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            errors.append(f"invalid elastic bound receipt for rank {rank}: {error}")
    result.update(per_rank=ranks, errors=errors)
    if errors:
        return dict(result, reason="elastic physical capacity evidence is incomplete or invalid")

    prompt_exceeds = [row["rank"] for row in ranks
                      if row["minimum_prompt_main_bytes"] > row["physical_main_budget_bytes"]]
    full_exceeds = [row["rank"] for row in ranks
                    if row["minimum_full_wave_main_bytes"] > row["physical_main_budget_bytes"]]
    result.update(prompt_impossible_ranks=prompt_exceeds, full_wave_impossible_ranks=full_exceeds)
    if prompt_exceeds:
        return dict(result, status="impossible", reason="even the best permitted level cannot hold all paged prompt main KV")
    if full_exceeds:
        return dict(result, status="impossible", reason="even the best permitted level cannot hold the paged full-wave main KV")
    return dict(result, reason="optimistic elastic physical-pool bound passes; full-wave admission remains unproven")

