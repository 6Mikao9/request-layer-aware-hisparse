"""Exercise exact NVTX-to-GPU attribution with the Nsight SQLite field layout."""

import sqlite3

import pytest

from benchmarks.nsys_pd_ordinals import analyze

def test_native_windows_validate_receipts_and_catalog_only_correlated_kernels(tmp_path):
    import json

    from benchmarks.nsys_engine_components import summarize
    from benchmarks.vllm_native_dispatch import SCHEMA

    path = tmp_path / "trace.sqlite"
    trace(path)
    with sqlite3.connect(path) as db:
        for rank in range(2):
            for ordinal, batch, lo, hi in ((33, 2, 31, 33), (34, 1, 34, 34)):
                label = f"hisparse_pd_native/rank={rank}/dispatch={ordinal}/B={batch}/Dmin={lo}/Dmax={hi}"
                if rank:
                    db.execute("UPDATE StringIds SET value=? WHERE id=?", (label, 1100 + ordinal))
                else:
                    db.execute("UPDATE NVTX_EVENTS SET text=? WHERE text LIKE ?", (label, f"%step={ordinal}/%"))
        for name in ("demangledName", "gridX", "gridY", "gridZ"):
            db.execute(f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN {name} INTEGER")
        db.executemany("INSERT INTO StringIds VALUES (?,?)", [
            (70, "hisparse_resolve_residency_kernel"),
            (71, "hisparse_invalidate_written_slots_kernel"),
            (72, "_decode_index_score_kernel"),
            (73, "unrelated_large_kernel"),
        ])
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET gridX=8, gridY=2, gridZ=1, demangledName=73")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=70 WHERE graphNodeId=1")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=71 WHERE graphNodeId=2")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET demangledName=72 WHERE correlationId=34 AND graphNodeId=1")
        # Round 34 deliberately used eager worker kernels on the same selected thread.
        db.execute("INSERT INTO StringIds VALUES (74, 'cudaLaunchKernel_v7000')")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET nameId=74 WHERE correlationId=34")
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=0 WHERE correlationId=34")
    receipt = dict(schema=SCHEMA,rank=0,steps=[{} for _ in range(35)],startup_steps_excluded=1,
                   native_nsys_window=dict(first=33,last=34,first_guard=32,last_guard=35,
                                           scope="verified_nonempty_worker_dispatch"))
    receipt["steps"][32] = {"progress":{"hash_a":33,"hash_b":31},"buckets":[4]}
    receipt["steps"][33] = {"progress":{"hash_a":34},"buckets":[]}
    for rank in range(2):
        (tmp_path / f"native-decode-{rank}.json").write_text(json.dumps(dict(receipt,rank=rank)))

    args = dict(first=33,last=34,tp_size=2,batch=8,native_receipts=tmp_path)
    report = summarize(path, **args)
    first, second = report["steps"][:2]
    assert (first["batch"],first["min_d"],first["max_d"],first["graph_bucket"]) == (2,31,33,4)
    assert first["forward_correlated"]["gpu_span_ns"] == 50
    assert first["graph"]["gpu_span_ns"] == 30
    assert {k["category"] for k in first["kernels"]} == {"kv_resolve_gather","kv_write_or_invalidate"}
    assert all(k["grid"] == (8,2,1) and k["in_graph"] for k in first["kernels"])
    assert second["graph"] is None and second["graph_bucket"] is None
    assert {k["category"] for k in second["kernels"]} == {"index_score_topk","kv_write_or_invalidate"}
    assert not any(k["in_graph"] for k in second["kernels"])
    assert "unrelated_large_kernel" not in json.dumps(report)
    assert "hash_a" not in json.dumps(report)

    with sqlite3.connect(path) as db:
        db.execute("UPDATE NVTX_EVENTS SET text=REPLACE(text,'Dmin=31','Dmin=32')")
    with pytest.raises(ValueError, match="differs from worker receipt"):
        summarize(path, **args)



def trace(path):
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
                start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER,
                correlationId INTEGER, graphNodeId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(
                start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER, correlationId INTEGER);
            INSERT INTO StringIds VALUES(1, 'cudaGraphLaunch_v10000'), (2, 'cudaMemcpyAsync_v3020');
        """)
        for rank in range(2):
            pid = (1 << 48) | ((rank + 100) << 24)
            tid = pid | 7
            device = 1 - rank  # Ranks come from NVTX, independent of device order.
            for ordinal in (32, 33, 34, 35):  # Guards enclose the selected window.
                start = ordinal * 100
                text = f"hisparse_pd/rank={rank}/step={ordinal}/B=8"
                text_id = 1000 + rank * 100 + ordinal
                if rank:
                    db.execute("INSERT INTO StringIds VALUES (?, ?)", (text_id, text))
                db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, ?, ?, ?)",
                           (start, start + 10, tid, None if rank else text, text_id if rank else None))
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?)", [
                    (start + 1, start + 2, tid, ordinal, 1),
                    (start + 3, start + 4, tid, ordinal + 100, 2),
                    # A different CPU thread's same-process launch also overlaps the CPU NVTX time.
                    (start + 1, start + 2, pid | 8, ordinal + 200, 1),
                ])
                gpu = start + 200 + 300 * rank
                db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?)", [
                    (gpu, gpu + 20, pid, device, ordinal, 1),
                    (gpu + 10, gpu + 30 + rank * 5, pid, device, ordinal, 2),
                    (gpu, gpu + 5000, pid, device, ordinal + 200, 3),
                ])
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, ?, ?)",
                           (gpu + 40, gpu + 50, pid, device, ordinal + 100))


def test_matches_ranks_and_ordinals_via_runtime_and_gpu_correlation(tmp_path):
    path = tmp_path / "trace.sqlite"
    trace(path)
    result = analyze(path, first=33, last=34, tp_size=2, batch=8)
    steps = result["steps"]
    assert [(s["rank"], s["ordinal"], s["device_id"], s["graph_correlation_id"]) for s in steps] == [
        (0, 33, 1, 33), (0, 34, 1, 34), (1, 33, 0, 33), (1, 34, 0, 34),
    ]
    assert steps[0]["graph"] == dict(gpu_span_ns=30, kernel_sum_ns=40, kernel_union_ns=30,
                                     kernel_overlap_excess_ns=10, kernel_count=2, activity_count=2)
    assert steps[2]["graph"]["gpu_span_ns"] == 35
    assert steps[0]["forward_correlated"]["gpu_span_ns"] == 50
    assert steps[0]["forward_correlated"]["kernel_sum_ns"] == 40


@pytest.mark.parametrize("mutation, message", [
    ("DELETE FROM NVTX_EVENTS WHERE text LIKE '%step=34/%'", "missing NVTX"),
    ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=NULL WHERE correlationId=33", "lacks process identity"),
    ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=0 WHERE correlationId=33", "no correlated kernel nodes"),
    ("UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET globalTid=globalTid-1 WHERE correlationId=233",
     "expected one CUDA Graph runtime launch"),
])
def test_incomplete_or_ambiguous_trace_is_rejected(tmp_path, mutation, message):
    path = tmp_path / "trace.sqlite"
    trace(path)
    with sqlite3.connect(path) as db:
        db.execute(mutation)
    with pytest.raises(ValueError, match=message):
        analyze(path, first=33, last=34, tp_size=2, batch=8)


@pytest.mark.parametrize("name_column", [None, "demangledName", "mangledName"])
def test_sparse_stages_are_bound_to_exact_graph_and_declared_offload_order(tmp_path, name_column):
    from benchmarks.nsys_minimax_attention import analyze as attention

    path = tmp_path / "trace.sqlite"
    trace(path)
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN shortName INTEGER")
        db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN streamId INTEGER")
        db.executemany("INSERT INTO StringIds VALUES (?, ?)", [
            (100, "load_cache_to_device_buffer_kernel"),
            (101, "_gqa_share_sparse_decode_kernel_impl"),
            (102, "_merge_topk_attn_out_kernel"),
            (103, "unattributed_mlp"),
        ])
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET shortName = 103")
        for rank in range(2):
            pid = (1 << 48) | ((rank + 100) << 24)
            for ordinal in (33, 34):
                start = ordinal * 100 + 1000 * rank
                for node, (lo, hi, name) in enumerate([
                    (200, 213, 100), (216, 231, 101), (232, 238, 102),
                    (240, 260, 103),  # Previous decoder layer MLP within the legacy period.
                    (261, 270, 101), (273, 278, 102),
                ], 10):
                    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               (start + lo, start + hi, pid, 1 - rank, ordinal, node, name, 128))
        if name_column:
            db.execute(f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN {name_column} INTEGER")
            db.execute("INSERT INTO StringIds VALUES (104, '_gqa_share_sparse_decode_kerne_4...')")
            db.execute(f"UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET {name_column}=shortName, shortName=104 "
                       "WHERE shortName=101")
    args = dict(first=33, last=34, tp_size=2, batch=8, layers=[0, 1])
    result = attention(path, **args, offloaded={0})
    first, second = result["steps"][0]["sparse_stages"]
    assert first["swap_route_kernel_ns"] == 13
    assert first["swap_to_merge_gpu_span_ns"] == 38
    assert second["main_to_merge_gpu_span_ns"] == 17
    assert second["swap_route_kernel_ns"] is None
    assert "whole decoder layer timings are unavailable" in result["measurement_scope"]
    with pytest.raises(ValueError, match="unexpected sparse kernel sequence"):
        attention(path, **args, offloaded={1})
    if name_column:
        with sqlite3.connect(path) as db:
            db.execute(f"UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET {name_column}=NULL")
        with pytest.raises(ValueError, match="unexpected sparse kernel sequence"):
            attention(path, **args, offloaded={0})


def test_same_stream_reported_timestamp_overlap_preserves_raw_spans():
    from benchmarks.nsys_minimax_attention import _sparse_stages

    records = [
        (107250567, 107313575, "swap", 128),
        (107312487, 107324487, "attention", 128),
        (107324519, 107327431, "merge", 128),
    ]
    row, = _sparse_stages(records, [3], {3}, "rank 0 ordinal 35")
    assert row["stream_id"] == 128
    assert row["reported_overlap_ns"] == 1088
    assert row["swap_route_kernel_ns"] == 63008
    assert row["main_attention_kernel_ns"] == 12000
    assert row["merge_kernel_ns"] == 2912
    assert row["main_to_merge_gpu_span_ns"] == 14944
    assert row["swap_to_merge_gpu_span_ns"] == 76864
    records[1] = (*records[1][:3], 129)
    with pytest.raises(ValueError, match="mixed sparse kernel streams"):
        _sparse_stages(records, [3], {3}, "rank 0 ordinal 35")
