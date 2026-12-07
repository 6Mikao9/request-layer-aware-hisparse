import pytest

from benchmarks.minimax_tp8_long_readiness import (
    CAPSULE_ROW_BYTES, minimum_native_b_pool, native_capacity_receipts, readiness,
)


def plan(lengths, **override):
    settings = dict(gpu_decode_bytes=24 << 30, gpu_p_bytes=40 << 30, host_budget_bytes=40 << 30,
                    host_ratio=5, d_levels=(32, 40))
    return readiness(lengths, **(settings | override))


def test_tp8_b32_capacity_and_exact_capsule_payload():
    lengths = [24 * 1024] * 32
    result = plan(lengths)
    assert result["batch"] == 32 and result["tp"] == 8
    assert result["native_b"]["hot_rows"] == 32 * 4224
    assert result["native_b"]["full_wave_rows"] == 32 * (24 * 1024 + 512)
    assert result["p_capsule"]["payload_bytes"] == 8 * sum(lengths) * CAPSULE_ROW_BYTES
    assert result["p_capsule"]["native_tp_required"] == 8
    assert result["native_b"]["status"] == "not_proven"
    assert not result["gpu_inference_verified"]


def test_guard_pages_separate_from_fixed_profile_target():
    lengths = [16 * 1024] * 32
    stock = minimum_native_b_pool(32 * (16 * 1024 + 512), 32 * 4224, 4)
    nominal = stock["gpu_payload_bytes"] - 128 * CAPSULE_ROW_BYTES
    result = plan(lengths, gpu_decode_bytes=nominal, host_ratio=4)
    assert result["native_b"]["status"] == "not_proven"
    assert result["native_b_stock_floor"]["profiled_payload_bytes"] == nominal
    assert plan(lengths, gpu_decode_bytes=nominal-1, host_ratio=4)["native_b"]["status"] == "impossible"


def test_detects_insufficient_rank_capacity_and_disk_space():
    lengths = [32 * 1024] * 32
    receipts = [dict(logical_capacity_rows=1_100_000, host_capacity_rows=1_100_000,
                     active_hot_rows=150_000, device_main_and_index_bytes=25 << 30) for _ in range(8)]
    receipts[6]["logical_capacity_rows"] = 1_000_000
    result = plan(lengths, measured_native=receipts, disk_free_bytes=1, gpu_p_bytes=2 << 30)
    assert result["native_b"]["status"] == "impossible"
    assert not result["p_capsule"]["full_wave_resident_fits"]
    assert result["p_capsule"]["single_request_fits"]
    assert not result["p_capsule"]["disk_payload_fits"]
    with pytest.raises(ValueError, match="32 sealed prompts"):
        plan(lengths[1:])


def test_b48_is_an_explicit_new_plan_and_keeps_all_48_requests():
    lengths = [28 * 1024] * 48
    with pytest.raises(ValueError, match="32 sealed prompts"):
        plan(lengths)
    result = plan(lengths, batch=48, gpu_decode_bytes=40 << 30, host_ratio=4,
                  host_budget_bytes=48 << 30)
    assert result["batch"] == 48 and result["native_b"]["full_wave_rows"] == 1_400_832
    assert result["native_b"]["hot_rows"] == 202_752
    assert result["native_b"]["status"] == "not_proven"
    assert result["d_fixed_level_floors"][0]["status"] == "impossible"
    assert result["d_fixed_level_floors"][1]["status"] == "not_proven"
    assert not result["p_capsule"]["full_wave_resident_fits"]


def test_measured_native_receipts_require_same_batch_and_pool_geometry():
    rows = [dict(page_size=128, effective_host_ratio=4) for _ in range(8)]
    summary = dict(arm="B", tp_size=8, batch=32, capacity_at_release=rows)
    assert native_capacity_receipts(summary, batch=32, host_ratio=4) is rows
    with pytest.raises(ValueError, match="requested batch"):
        native_capacity_receipts(summary, batch=48, host_ratio=4)
    with pytest.raises(ValueError, match="host ratio"):
        native_capacity_receipts(summary, batch=32, host_ratio=5)
