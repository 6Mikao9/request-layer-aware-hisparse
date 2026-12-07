import sqlite3
from types import SimpleNamespace

import pytest

from benchmarks.minimax_layer_markers import MARKERS, _wrap, analyze
from benchmarks.test_nsys_pd_ordinals import trace


def marker_trace(path):
    trace(path)
    with sqlite3.connect(path) as db:
        for field in ("shortName", "demangledName", "streamId"):
            db.execute(f"ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN {field} INTEGER")
        db.executemany("INSERT INTO StringIds VALUES (?,?)", enumerate(
            (*MARKERS, "load_cache_to_device_buffer_kernel", "truncated..."), 90))
        keys = db.execute("SELECT DISTINCT globalPid, deviceId, correlationId "
                          "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId=1").fetchall()
        timings = (
            (0, 1, 90), (4, 5, 91), (6, 9, 94), (11, 12, 92), (16, 17, 93),
            (21, 22, 90), (24, 25, 91), (26, 27, 92), (31, 32, 93),
        )
        for pid, device, correlation in keys:
            db.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL "
                "(start,end,globalPid,deviceId,correlationId,graphNodeId,shortName,demangledName,streamId) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                ((9000 + a, 9000 + b, pid, device, correlation, i, 95, name, 7)
                 for i, (a, b, name) in enumerate(timings, 100)),
            )


def test_correlates_boundary_nodes_and_native_swap(tmp_path):
    path = tmp_path / "trace.sqlite"
    marker_trace(path)
    result = analyze(path, first=33, last=34, tp_size=2, batch=8, layers=[0, 1], offloaded={0})
    assert len(result["steps"]) == 4
    for row in result["steps"]:
        assert row["module_boundaries"] == [
            dict(layer=0, decoder_ns=15, attention_ns=6, swap_ns=3),
            dict(layer=1, decoder_ns=9, attention_ns=1, swap_ns=0),
        ]


@pytest.mark.parametrize(("change", "failure"), [
    ("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphNodeId=101 AND correlationId=33",
     "unordered"),
    ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=9 WHERE graphNodeId=101",
     "stream"),
    ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET streamId=9 WHERE graphNodeId=102",
     "swap count or stream"),
    ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=901 WHERE graphNodeId=101 AND correlationId=34",
     "template changed"),
])
def test_rejects_invalid_marker_attribution(tmp_path, change, failure):
    path = tmp_path / "trace.sqlite"
    marker_trace(path)
    with sqlite3.connect(path) as db:
        db.execute(change)
    with pytest.raises(ValueError, match=failure):
        analyze(path, first=33, last=34, tp_size=2, batch=8, layers=[0, 1], offloaded={0})


def test_wrapper_marks_only_capture_and_keeps_call_contract():
    fake_cuda = SimpleNamespace(is_current_stream_capturing=lambda: False)
    events = []

    def original(owner, x, *, bias):
        events.append("body")
        return owner + x + bias

    wrapped = _wrap(original, events.append, SimpleNamespace(cuda=fake_cuda), 0, 3)
    assert wrapped(2, 3, bias=4) == 9
    assert events == ["body"]
    fake_cuda.is_current_stream_capturing = lambda: True
    assert wrapped(2, 3, bias=4) == 9
    assert events == ["body", 0, "body", 3]


def test_decoder_startup_receipt_fires_once_and_ignores_prefill_capture():
    fake_cuda = SimpleNamespace(is_current_stream_capturing=lambda: True)
    events = []
    wrapped = _wrap(lambda _, *args, **kwargs: "result", events.append,
                    SimpleNamespace(cuda=fake_cuda), 0, 3,
                    on_capture=lambda: events.append("receipt"), decode_only=True)
    prefill = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False))
    decode = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    assert wrapped(None, None, None, prefill) == "result"
    assert events == []
    assert wrapped(None, forward_batch=decode) == "result"
    assert wrapped(None, None, None, decode) == "result"
    assert events == ["receipt", 0, 3, 0, 3]
