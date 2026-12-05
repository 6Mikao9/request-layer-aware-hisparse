"""Check gather and resolve coverage against the Nsight SQLite field layout."""

import sqlite3

import pytest

from benchmarks.nsys_glm_side_overlap import analyze

RECEIPT = dict(first=64, last=64, ranks=[dict(rank=rank, steps=1, buckets=[4]) for rank in range(4)])
NAMES = {1: "cudaGraphLaunch_v10000", 2: "sparse_decode_gqa", 3: "marlin::gemm",
         4: "hisparse_gather_compact_kernel", 5: "hisparse_resolve_residency_kernel"}


def trace(path, resolve_start):
    """One B4 Graph step per rank: attention, GEMM, two gathers and one resolve at ``resolve_start``."""
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER, text TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(
                start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start INTEGER, end INTEGER, globalPid INTEGER, deviceId INTEGER, contextId INTEGER,
                streamId INTEGER, correlationId INTEGER, graphNodeId INTEGER, demangledName INTEGER);
        """)
        db.executemany("INSERT INTO StringIds VALUES (?,?)", NAMES.items())
        for rank in range(4):
            pid = (rank + 1) << 24
            db.execute("INSERT INTO NVTX_EVENTS VALUES (1000,2000,?,?)", (pid | 7, f"glm-side/rank={rank}/D=64/B=4"))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1010,1020,?,5,1)", (pid | 7,))
            kernels = [(1100, 1200, 1, 2), (1230, 1400, 1, 3), (1240, 1250, 2, 4), (1395, 1405, 2, 4),
                       (resolve_start, resolve_start + 30, 2, 5)]
            db.executemany("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,1,?,5,?,?)",
                           [(lo, hi, pid, rank, stream, node + 1, name)
                            for node, (lo, hi, stream, name) in enumerate(kernels)])


@pytest.mark.parametrize("resolve_start,uncovered", [(1200, 30), (1232, 0), (1390, 20)])
def test_resolve_counts_as_exposed_unless_compute_runs_beside_it(tmp_path, resolve_start, uncovered):
    path = tmp_path / "trace.sqlite"
    trace(path, resolve_start)
    report = analyze(path, RECEIPT, 2, 1)
    assert report["rank_steps"] == 4 and report["overlap_fraction"] == 0.75
    assert all((row["gather_ns"], row["uncovered_ns"], row["resolves"], row["resolve_ns"],
                row["resolve_uncovered_ns"]) == (20, 5, 1, 30, uncovered) for row in report["steps"])
    assert report["longest_rank_p50_us"]["resolve"] == 0.03
    assert report["longest_rank_p50_us"]["resolve_uncovered"] == uncovered / 1e3
    # The resolve is not compute: it cannot cover a gather that runs right after it on the same stream.
    assert all(row["compute_overlap_ns"] == 15 for row in report["steps"])


def test_resolve_count_and_attribution_are_checked(tmp_path):
    path = tmp_path / "trace.sqlite"
    trace(path, 1232)
    assert analyze(path, RECEIPT, 2)["steps"][0]["resolves"] == 1
    with pytest.raises(ValueError, match="unexpected GLM GPU work"):
        analyze(path, RECEIPT, 2, 3)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=9 WHERE demangledName=5 AND deviceId=2")
    with pytest.raises(ValueError, match="unattributed gather or resolve kernels: 1"):
        analyze(path, RECEIPT, 2, 1)
