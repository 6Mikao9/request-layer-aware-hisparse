import sqlite3

import pytest

from benchmarks.minimax_arrival_nsys_summary import analyze


def fixture():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
        CREATE TABLE StringIds(id INTEGER,value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,
                                                correlationId INTEGER,nameId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,globalPid INTEGER,
                                               deviceId INTEGER,correlationId INTEGER,graphNodeId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES(0,1000,9,'hisparse_arrival_measure',NULL);
        INSERT INTO StringIds VALUES(1,'cudaGraphLaunch_v10000'), (2,'cudaEventSynchronize_v3020'),
                                    (3,'hisparse_arrival_whole_restore');
    """)
    ranks = {}
    for rank in range(8):
        process = 301 + rank
        ranks[rank] = process
        tid, pid = (process << 24) | 5, process << 24
        db.executemany("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,?)", [
            (90, 110, tid, "hisparse_arrival_commit", None),
            (350, 440, tid, "hisparse_arrival_commit", None),
            (360, 395, tid, None, 3),
            (425, 435, tid, "hisparse_arrival_agree", None),
        ])
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?,?)", [
            (300, 305, tid, 71, 1), (410, 420, tid, 72, 2), (500, 505, tid, 73, 1),
            (880, 885, tid, 74, 1),
        ])
        # Correlations repeat across processes, as on real TP workers.
        db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?)", [
            (310, 340, pid, rank, 71, 1), (320, 350, pid, rank, 71, 2),
            (510, 520, pid, rank, 73, 1), (886, 901, pid, rank, 74, 1),
        ])
    return db, ranks


def test_process_correlation_and_bounded_activity():
    db, ranks = fixture()
    summary = analyze(db, ranks, trim_ns=100)
    assert summary["analyzed_window_ns"] == 800
    assert len(summary["ranks"]) == 8
    row = summary["ranks"][0]
    assert row["nvtx_host_wall"]["commit_ns"]["median"] == 90
    assert row["dropped_nvtx"]["commit"] == 1
    assert row["graph_gpu"]["kernel_sum_ns"]["max"] == 60
    assert row["graph_gpu"]["kernel_union_ns"]["max"] == 40
    assert row["graph_gpu"]["kernel_overlap_excess_ns"]["max"] == 20
    assert row["commit_cuda_event_synchronize_ns"]["median"] == 10
    assert row["host_graph_submit_gap_ns"]["median"] == 195
    assert row["commit_overlap_with_submit_gap_ns"]["median"] == 90
    assert row["truncated_graph_launches"] == 1


def test_missing_rank_and_gpu_correlation_fail_closed():
    db, ranks = fixture()
    with pytest.raises(ValueError, match="process keys"):
        analyze(db, dict(list(ranks.items())[:-1]), trim_ns=100)
    db.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE globalPid=? AND correlationId=73", (ranks[7] << 24,))
    with pytest.raises(ValueError, match="rank 7.*correlated GPU activity"):
        analyze(db, ranks, trim_ns=100)


def test_unknown_export_schema_is_explicit():
    db, ranks = fixture()
    db.execute("ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL RENAME COLUMN graphNodeId TO foreignNode")
    with pytest.raises(ValueError, match="graphNodeId"):
        analyze(db, ranks, trim_ns=100)


def test_unlabelled_async_trace_requires_pairing():
    db, ranks = fixture()
    tid = (ranks[0] << 24) | 5
    db.execute("INSERT INTO StringIds VALUES(4,'hisparse_arrival_async_commit_restore')")
    db.execute("INSERT INTO NVTX_EVENTS VALUES(380,390,?,NULL,4)", (tid,))
    with pytest.raises(ValueError, match="paired NVTX sequence"):
        analyze(db, ranks, trim_ns=100)


def async_fixture():
    db, ranks = fixture()
    db.execute("UPDATE StringIds SET value='hisparse_arrival_async_commit_restore:1' WHERE id=3")
    for process in ranks.values():
        tid = (process << 24) | 6
        db.execute("INSERT INTO NVTX_EVENTS VALUES(315,330,?,'hisparse_arrival_cpu_copy:1',NULL)", (tid,))
    return db, ranks


def test_async_pairs_background_and_scheduler_without_summing_threads():
    db, ranks = async_fixture()
    summary = analyze(db, ranks, trim_ns=100)
    assert summary["schema"] == "minimax-arrival-nsys-async-summary-v1"
    rank0 = summary["ranks"][0]
    assert rank0["nvtx_host_wall"]["commit_ns"]["median"] == 90
    assert rank0["nvtx_host_wall"]["async_commit_restore_ns"]["median"] == 35
    assert rank0["background_cpu_copy_ns"]["median"] == 15
    assert rank0["background_cpu_copy_overlap_with_submit_gap_ns"]["median"] == 15
    assert rank0["host_graph_submit_gap_ns"]["median"] == 195
    assert "whole_restore_ns" not in rank0["nvtx_host_wall"]


@pytest.mark.parametrize(("mutation", "message"), [
    ("mixed", "mixed synchronous"),
    ("scheduler_copy", "distinct single background"),
    ("no_pair", "unique paired background"),
    ("truncated", "lacks complete async commit"),
])
def test_async_rejects_unqualified_range_evidence(mutation, message):
    db, ranks = async_fixture()
    tid, worker = (ranks[0] << 24) | 5, (ranks[0] << 24) | 6
    if mutation == "mixed":
        db.execute("INSERT INTO NVTX_EVENTS VALUES(800,810,?,'hisparse_arrival_whole_restore',NULL)", (tid,))
    elif mutation == "scheduler_copy":
        db.execute("UPDATE NVTX_EVENTS SET globalTid=? WHERE globalTid=?", (tid, worker))
    elif mutation == "no_pair":
        db.execute("UPDATE NVTX_EVENTS SET text='hisparse_arrival_cpu_copy:2' WHERE globalTid=?", (worker,))
    else:
        db.execute("UPDATE NVTX_EVENTS SET start=90 WHERE globalTid=?", (worker,))
    with pytest.raises(ValueError, match=message):
        analyze(db, ranks, trim_ns=100)


def test_async_excludes_truncated_pairs_and_unsubmitted_copies():
    db, ranks = async_fixture()
    tid, worker = (ranks[0] << 24) | 5, (ranks[0] << 24) | 6
    db.execute("UPDATE NVTX_EVENTS SET start=90,end=110 WHERE globalTid=?", (worker,))
    db.executemany("INSERT INTO NVTX_EVENTS VALUES(?,?,?,?,?)", [
        (550, 560, worker, "hisparse_arrival_cpu_copy:2", None),
        (600, 650, tid, "hisparse_arrival_commit", None),
        (605, 615, tid, "hisparse_arrival_async_commit_restore:2", None),
        (635, 640, tid, "hisparse_arrival_agree", None),
        (740, 760, worker, "hisparse_arrival_cpu_copy:3", None),
    ])
    db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(620,625,?,75,2)", (tid,))
    rank0 = analyze(db, ranks, trim_ns=100)["ranks"][0]
    assert rank0["background_cpu_copy_ns"]["count"] == 1
    assert rank0["background_cpu_copy_ns"]["median"] == 10
    assert rank0["nvtx_host_wall"]["commit_ns"]["count"] == 1
    assert rank0["dropped_nvtx"]["commit_background_truncated"] == 1
    assert rank0["dropped_nvtx"]["unpaired_cpu_copy"] == 1
