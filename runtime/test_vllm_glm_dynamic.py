import pytest

from runtime.vllm_glm_dynamic_layout import CANDIDATE_GPU_BUDGET_BYTES, CANDIDATE_HOST_GIB, max_graph_bucket_preflight
from runtime.vllm_glm_dynamic_policy import DEFAULT_TIERS, GLM53_GROUPS, GLM53_LAYERS, GLM53_OWNERS, GlmDynamicState, default_glm53_order


def test_glm53_dynamic_tiers_and_owner_follower_transitions():
    order = default_glm53_order()
    assert len(order) == GLM53_LAYERS and set(order) == set(range(GLM53_LAYERS))
    # First 57 entries must all be followers!
    assert set(order[:57]).isdisjoint(GLM53_OWNERS)
    # Final 3 layers are followers (75, 76, 77) in group 18 ([74, 75, 76, 77])
    assert {75, 76, 77} <= set(order[:57])

    verified_batches = []
    state = GlmDynamicState(tiers=DEFAULT_TIERS, layer_order=order, dwell_steps=2, low_watermark_blocks=64)
    assert state.active_count() == 0

    expected_ladder = [19, 38, 57, 65, 73, 78]
    for exp_s in expected_ladder:
        s, action = state.step_demand(free_blocks=0, deficit_blocks=12, verified_host_callback=verified_batches.append)
        assert action == "scale_up" and s == exp_s
        st = state.owner_status()
        if exp_s <= 57:
            assert not st["offloaded_owners"]
            assert st["resident_owner_with_offloaded_followers"]
        else:
            # Post-S57 tiers involve owners AND keep all followers offloaded (no cross-tier owner before followers)
            assert st["offloaded_owners"]
            assert not st["cross_tier_owner_offloaded_before_all_followers"]

    assert [sum(len(b) for b in [verified_batches])] == [len(expected_ladder)]
    assert state.active_count() == 78
    assert state.owner_status()["final_three_layers_offloaded"] == [75, 76, 77]
    assert state.owner_status()["singleton_owners_offloaded"] == [0, 1]

    # Dwell + scale down + recovery
    s, a1 = state.step_demand(free_blocks=128, deficit_blocks=0)
    assert a1 == "dwell" and s == 78
    s, a2 = state.step_demand(free_blocks=128, deficit_blocks=0)
    assert a2 == "scale_down" and s == 73


def test_glm53_max_graph_bucket_startup_preflight():
    res = max_graph_bucket_preflight(
        gpu_kv_bytes=CANDIDATE_GPU_BUDGET_BYTES,
        host_gib=CANDIDATE_HOST_GIB,
        max_graph_bucket=16,
        max_context=33280,
    )
    assert res["gpu_blocks"] == 77190
    assert res["feasible"] is True
    assert res["remaining_vram_bytes"] >= 4 * (1024**3)
