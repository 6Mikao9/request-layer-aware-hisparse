import json
from hashlib import sha256

import pytest

from benchmarks.minimax_pd_steady import collect, wave_identity
from benchmarks.summarize_minimax_sgl_runs import CAPACITY, aggregate, _capacity


def test_joint_capacity_counts_unmapped_physical_once_and_not_virtual_bytes():
    row = dict.fromkeys(CAPACITY, 0)
    row.update(main_physical_bytes=64, index_device_bytes=32,
               shared_unmapped_physical_bytes=16, device_main_and_index_bytes=112,
               index_virtual_capacity_bytes=256, physical_pool_scope="joint_main_and_index_vmm")
    assert _capacity([row])[0]["device_main_and_index_bytes"] == 112
    row["device_main_and_index_bytes"] = 64 + 256
    with pytest.raises(ValueError, match="physical budget"):
        _capacity([row])


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def completed(root, arm, *, diff=False, tp=4):
    wave = [dict(rid=f"b1-import-{i + 50:016x}", sha=f"{i + 200:064x}",
                 input_sha=f"{i + 300:064x}", length=9120 + i, first=8000 + i)
            for i in range(2)]
    outputs = [dict(rid=row["rid"], first=row["first"], count=513, decode_count=512,
                    sha256=f"{10000 + i + int(diff and i == 1):064x}") for i, row in enumerate(wave)]
    identity = wave_identity(wave, tp)
    save(root / "plan.json", dict(arm=arm, tp_size=tp, batch=2, warm=32, steps=256,
                                 decode_outputs=512, stream=True, identity=identity))
    save(root / "wave.json", wave)
    capacity = dict.fromkeys(CAPACITY, 128)
    capacity.update(host_main_bytes=0 if arm == "A" else 4096, main_physical_bytes=5000,
                    index_device_bytes=3000, active_level=None if arm in ("A", "B") else 0)
    for rank in range(tp):
        events = root / "events"
        ready = [dict(event="ready", rank=rank, rid=e["rid"], slot=i, length=e["length"],
                      resident=arm == "A", cold=arm != "A") for i, e in enumerate(wave)]
        (events).mkdir(parents=True, exist_ok=True)
        rows = [*ready, dict(event="release", rank=rank, rids=[e["rid"] for e in wave])]
        (events / f"wave-rank-{rank}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        row = dict(rank=rank, native_overlap=True, real_B=2, start_ordinal=33, stop_ordinal_exclusive=289,
                   returned_graphs=513, host_elapsed_ms=5100 + rank, cuda_elapsed_ms=5000 + rank,
                   outputs=outputs, capacity_at_release=capacity, capacity_at_end=capacity,
                   profile_range=None, gpu_uuid=f"private-GPU-{rank}", host_start_ns=100, host_stop_ns=200)
        if arm in ("D", "E"):
            def state(ordinal, level):
                return dict(ordinal=ordinal, level=level, fill_pending=False,
                            offloaded_units=level, total_units=60, offloaded_layers=[3] if level else [])
            row.update(resident_import_proof=dict(requests=2, positions_per_layer=8),
                       import_state=state(0, 0), decode_steps=512, actual_batch=2,
                       full_graph_ordinals=list(range(1, 513)),
                       transition_trace=dict(first_decode=state(1, 0), committed=[state(100, 1)],
                                             complete_through=512))
        save(events / f"steady-rank-{rank}.json", row)
        for entry in wave:
            save(events / entry["rid"] / f"import-rank-{rank}.json", dict(
                rank=rank, manifest=entry["sha"], rows=entry["length"], readback_layers=60,
                first_token=entry["first"], rid_sha256=sha256(entry["rid"].encode()).hexdigest(),
            ))
    summary = collect(root / "events", wave, 256, arm, tp_size=tp)
    summary.update(identity=identity, client_outputs_verified=True,
                   independent_native_reference_verified=False,
                   output_consistency=dict(status="suffix_mismatch" if diff else "matching",
                                           matching_requests=1 if diff else 2, reference_arm="B"),
                   gpu_clocks={str(i): {"samples": 10, "sm_mhz": [1410, 1410],
                                        "memory_mhz": [1593, 1593], "uuid": f"private-GPU-{i}"}
                               for i in range(tp)})
    save(root / ("performance-complete.json" if diff else "complete.json"), summary)
    save(root / "private-client-events.json",
         {wave[i]["rid"]: [(n, n * (5 + i * 5) * 1000000) for n in range(1, 513)] for i in range(2)})
    return wave, outputs


def test_tp8_placement_requires_agreement_in_eighth_rank(tmp_path):
    completed(tmp_path, "D", tp=8)
    assert aggregate([tmp_path])["runs"][0]["placement"]["measured_window"]["kind"] == "contains-transition"
    receipt = tmp_path / "events" / "steady-rank-7.json"
    row = json.loads(receipt.read_bytes())
    row["transition_trace"]["committed"][0]["ordinal"] += 1
    save(receipt, row)
    assert aggregate([tmp_path])["runs"][0]["placement"] == {
        "scope": "rank residency evidence incomplete or inconsistent"
    }


def test_recomputes_public_cadence_and_private_hash_match_counts(tmp_path):
    wave, outputs = completed(tmp_path / "A", "A")
    completed(tmp_path / "D", "D", diff=True)
    report = aggregate([tmp_path / "A", tmp_path / "D"])
    a, d = report["runs"]
    assert a["cadence"]["nominal_progress_tokens"] == 512
    assert a["cadence"]["actual_window_received_tokens"] > 512
    assert a["graph"]["returned_per_rank"] == [513]*4
    assert d["placement"]["measured_window"]["kind"] == "contains-transition"
    assert d["capacity_at_release"][0]["device_main_and_index_bytes"] == 8000
    assert report["same_wave_output_matches"] == [dict(
        left_run=1, right_run=2, requests=2, boundary_matches=2, suffix_matches=1, full_matches=1,
        left_requested_projection_backend="bf16", right_requested_projection_backend="bf16",
        same_requested_projection=True)]
    assert a["requested_projection_backend"] == "bf16" and a["marlin_extension_sha256"] is None
    serialized = json.dumps(report)
    for value in (wave[0]["rid"], wave[0]["input_sha"], outputs[0]["sha256"], "private-GPU", "frontier_ns"):
        assert value not in serialized


def test_cross_backend_pair_checks_plan_provenance_without_claiming_live_backend(tmp_path):
    legacy, marlin = tmp_path / "A", tmp_path / "D"
    completed(legacy,"A")
    completed(marlin,"D")
    extension = "d"*64
    for path in (marlin/"plan.json", marlin/"complete.json"):
        record=json.loads(path.read_bytes())
        record.update(requested_projection_backend="marlin", marlin_extension_sha256=extension)
        save(path,record)
    result=aggregate([legacy,marlin])
    run=result["runs"][1]
    assert run["requested_projection_backend"]=="marlin"
    assert run["marlin_extension_sha256"]==extension
    assert run["projection_provenance"]=="requested_only"
    pair=result["same_wave_output_matches"][0]
    assert pair["full_matches"]==2 and pair["same_requested_projection"] is False
    assert pair["left_requested_projection_backend"]=="bf16"
    assert pair["right_requested_projection_backend"]=="marlin"
    path=marlin/"complete.json"
    record=json.loads(path.read_bytes())
    record["marlin_extension_sha256"]="e"*64
    save(path,record)
    with pytest.raises(ValueError,match="differs"):
        aggregate([marlin])
    record["marlin_extension_sha256"]=None
    save(path,record)
    with pytest.raises(ValueError,match="invalid requested"):
        aggregate([marlin])


@pytest.mark.parametrize("damaged", ["graph", "event"])
def test_rejects_rank_or_client_coverage_gap(tmp_path, damaged):
    root = tmp_path / "B"
    wave, _ = completed(root, "B")
    if damaged == "graph":
        path = root / "events" / "steady-rank-1.json"
        row = json.loads(path.read_bytes())
        row["returned_graphs"] = 510
        save(path, row)
    else:
        path = root / "private-client-events.json"
        events = json.loads(path.read_bytes())
        events.pop(wave[0]["rid"])
        save(path, events)
    with pytest.raises(ValueError):
        aggregate([root])
