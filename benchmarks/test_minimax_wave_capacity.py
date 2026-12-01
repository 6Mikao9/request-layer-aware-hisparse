"""CPU tests for fail-fast MiniMax wave capacity auditing."""

import json

from benchmarks.minimax_wave_capacity import audit


def bound(rank, *, low=1, high=1, chunks=1644, mode="steady"):
    return dict(event="hisparse_elastic_bound", rank=rank, tp_size=4, model="minimax_m3",
                mode=mode, chunk_bytes=2 << 20, physical_chunks=chunks,
                resolved_config=dict(controller=dict(min_level=low, max_level=high),
                                     layers=dict(eviction_order=[list(range(8)), list(range(8, 60))])),
                levels=[
                    dict(level=0, bytes_per_token=30720.0, tokens=100000),
                    dict(level=1, bytes_per_token=26624.0, tokens=114560),
                    dict(level=2, bytes_per_token=0.0, tokens=200000),
                ])


def worker_log(receipts):
    return "\n".join(map(json.dumps, receipts))


def test_joint_index_payload_uses_the_shared_physical_budget():
    receipts = [bound(rank, high=2, chunks=16) for rank in range(4)]
    for receipt in receipts:
        receipt["physical_pool_scope"] = "main_and_index"
        # Even all main layers offloaded retain the logical index.
        receipt["levels"][-1]["bytes_per_token"] = 15360.0
    result = audit(dict(page_size=128), [dict(length=8192)], "D", 4, worker_log(receipts))
    assert result["status"] == "impossible"
    assert result["per_rank"][0]["physical_pool_scope"] == "main_and_index"
    assert result["per_rank"][0]["minimum_prompt_main_bytes"] == 8192 * 15360


def test_native_uses_per_request_page_rounding_and_decode_growth():
    entries = [dict(length=129), dict(length=255)]
    result = audit(dict(max_total_num_tokens=512, page_size=128), entries, "A", 4, None)
    assert (result["prompt_rows"], result["full_wave_rows"]) == (512, 1536)
    assert result["status"] == "impossible"
    assert "full-wave decode" in result["reason"]
    assert audit(dict(max_total_num_tokens=1536), entries, "A", 4, None,
                 page_rows=128)["status"] == "feasible"


def test_page_size_is_required_and_conflicting_values_are_rejected():
    entries = [dict(length=129)]
    assert audit(dict(max_total_num_tokens=128), entries, "A", 4, None)["status"] == "not_proven"
    result = audit(dict(max_total_num_tokens=128, page_size=64), entries, "A", 4, None, page_rows=128)
    assert result["status"] == "not_proven"
    assert "conflicting" in result["reason"]
    result = audit(dict(max_total_num_tokens=128, page_size=64), entries, "A", 4, None)
    assert result["prompt_rows"] == 192


def test_native_hisparse_separates_logical_host_and_hot_limits():
    entries = [dict(length=8192) for _ in range(8)]
    info = dict(max_total_num_tokens=65536, page_size=128)
    assert audit(info, entries, "B", 4, None)["status"] == "not_proven"
    capacities = dict(logical_capacity_rows=131072, host_capacity_rows=131072,
                      hot_capacity_rows=65536, hot_rows_per_request=4224)
    result = audit(info, entries, "B", 4, None, **capacities)
    assert result["status"] == "feasible"
    assert result["required_hot_rows"] == 33792
    for field, capacity in (("logical_capacity_rows", 65536), ("host_capacity_rows", 65536),
                            ("hot_capacity_rows", 32768)):
        result = audit(info, entries, "B", 4, None, **dict(capacities, **{field: capacity}))
        assert result["status"] == "impossible"


def test_fixed_level_long_b8_impossible_even_excluding_decode_growth(tmp_path):
    entries = [dict(length=n) for n in [28000] * 7 + [28504]]
    log = tmp_path / "server.log"
    log.write_text(worker_log(bound(rank) for rank in range(4)))
    result = audit(dict(max_total_num_tokens=112128, page_size=128), entries, "D", 4, log)
    assert result["status"] == "impossible"
    assert result["prompt_tokens"] == 224504
    assert result["prompt_impossible_ranks"] == [0, 1, 2, 3]
    for rank in result["per_rank"]:
        assert rank["physical_main_budget_bytes"] == 1644 * (2 << 20)
        assert rank["minimum_prompt_main_bytes"] == 26624 * result["prompt_rows"]
        assert rank["minimum_bytes_level"] == 1


def test_elastic_uses_best_permitted_level_and_ignores_initial_row_ceiling():
    log = worker_log(bound(rank, high=2, mode="smooth") for rank in range(4))
    result = audit(dict(max_total_num_tokens=8, page_size=128), [dict(length=100000)], "E", 4, log)
    assert result["status"] == "not_proven"
    assert not result["errors"]
    assert result["full_wave_impossible_ranks"] == []
    assert all(row["minimum_bytes_level"] == 2 for row in result["per_rank"])


def test_any_rank_can_fail_decode_growth_bound_without_prompt_failure():
    receipts = [bound(rank) for rank in range(3)] + [bound(3, chunks=10)]
    result = audit({}, [dict(length=768)], "D", 4, worker_log(receipts), page_rows=128)
    assert result["status"] == "impossible"
    assert result["prompt_impossible_ranks"] == []
    assert result["full_wave_impossible_ranks"] == [3]


def test_missing_duplicate_or_corrupt_elastic_receipts_never_prove_capacity():
    receipts = [bound(0), bound(0), bound(1), bound(2)]
    result = audit({}, [dict(length=999999)], "D", 4, worker_log(receipts), page_rows=128)
    assert result["status"] == "not_proven"
    assert "duplicate elastic bound receipt for rank 0" in result["errors"]
    assert "missing elastic bound receipts for ranks [3]" in result["errors"]

    receipts = [bound(rank) for rank in range(4)]
    del receipts[-1]["levels"][1]
    result = audit({}, [dict(length=999999)], "D", 4, worker_log(receipts), page_rows=128)
    assert result["status"] == "not_proven"
    assert "missing permitted elastic level geometry" in result["errors"][0]
