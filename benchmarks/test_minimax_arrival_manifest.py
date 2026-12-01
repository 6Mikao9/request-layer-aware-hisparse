import hashlib
import json

import pytest

from benchmarks.minimax_arrival_manifest import build_plan


def fixture():
    entries = [dict(rid=f"source-{n}", sha=f"{n:064x}", input_sha=f"{100+n:064x}",
                    length=24576+n, first=987654) for n in range(32)]
    capsule = dict(schema="minimax-native-tp8-v1", identity=hashlib.sha256(json.dumps(
        [(e["sha"], e["input_sha"]) for e in entries]).encode()).hexdigest(),
        requests={e["rid"]: dict(selector_manifest=e["sha"], input_sha=e["input_sha"],
                                first=e["first"], ranks=[[[0, e["length"], "f"*64]] for _ in range(8)])
                  for e in entries})
    return entries, capsule


def plan(entries, capsule, **overrides):
    raw = json.dumps(capsule).encode()
    opts = dict(capsule_sha256=hashlib.sha256(raw).hexdigest(), target_rps="2.5",
                warmup_s="0.8", measured_s=8, drain_s=3, run_id="trial",
                source_bank_size=16, host_bytes_per_rank=1000, numa_ranks=4,
                max_inflight=32, graph_buckets=[1, 2, 4, 8, 16, 32])
    return build_plan(entries, raw, **(opts | overrides))


def test_exact_schedule_and_subset_resource_identity():
    entries, capsule = fixture()
    result = plan(entries, capsule)
    assert result == plan(entries, capsule)
    assert result["wave_identity"] == capsule["identity"]
    assert len(result["sources"]) == 16 and len(result["arrivals"]) == 22
    assert [row["phase"] for row in result["arrivals"][:3]] == ["warmup", "warmup", "measured"]
    assert result["arrivals"][2]["at_s"] == 0.8
    assert result["arrivals"][16]["source_rid"] == "source-0"
    assert len({row["transport_rid"] for row in result["arrivals"]}) == 22
    assert result["arrivals"][0]["transport_rid"] != plan(entries, capsule, run_id="other")["arrivals"][0]["transport_rid"]
    assert result["phases"][-1] == {"name": "drain", "start_s": 8.8, "end_s": 11.8}
    assert "987654" not in json.dumps(result)
    expected = 3 * 60 * 128 * 2 * sum(e["length"] for e in entries[:16])
    assert result["resources"]["source_bank_bytes_per_rank"] == expected
    assert result["resources"]["numa_combined_lower_bound_bytes"] == 4 * (expected + 1000)
    assert result["resources"]["combined_lower_bound_bytes"] == 8 * (expected + 1000)
    assert result["declared_limits"]["graph_buckets"][-1] == 32
    assert result["source_bank_sha256"] != plan(entries, capsule, source_bank_size=17)["source_bank_sha256"]
    with pytest.raises(ValueError, match="NUMA"):
        plan(entries, capsule, numa_headroom_bytes=4 * (expected + 1000) - 1)


@pytest.mark.parametrize("field,value", [("first", True), ("first", 9), ("sha", "a"*64),
                                         ("input_sha", "a"*64), ("length", 24577)])
def test_unselected_source_still_must_match_full_capsule(field, value):
    entries, capsule = fixture()
    entries[-1][field] = value
    with pytest.raises(ValueError):
        plan(entries, capsule)


def test_rejects_unsigned_wrong_order_and_incomplete_bank():
    entries, capsule = fixture()
    with pytest.raises(ValueError, match="SHA256"):
        plan(entries, capsule, capsule_sha256="0"*64)
    with pytest.raises(ValueError, match="source order"):
        plan(entries[::-1], capsule)
    with pytest.raises(ValueError, match="full sealed wave"):
        plan(entries[:16], capsule)
    with pytest.raises(ValueError, match="source_bank_size"):
        plan(entries, capsule, source_bank_size=15)
    with pytest.raises(ValueError, match="no arrivals"):
        plan(entries, capsule, measured_s=0.01, warmup_s=0.01)
