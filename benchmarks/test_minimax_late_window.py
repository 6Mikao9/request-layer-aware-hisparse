"""CPU coverage for late MiniMax windows with a real lookahead step."""

from hashlib import sha256
from io import BytesIO
import json
import sys
from types import SimpleNamespace as NS

import pytest

from benchmarks import minimax_pd_steady as steady
from benchmarks import minimax_steady_window as worker


WARM, STEPS = 415, 96


class Event:
    def __init__(self):
        self.recorded = []

    def record(self, stream):
        self.recorded.append(stream)

    def synchronize(self):
        assert self.recorded

    def elapsed_time(self, other):
        assert self.recorded and other.recorded
        return 96.0


def batch_fixture():
    requests = [NS(rid=f"request-{i}", output_ids=[i] * worker.OUTPUT) for i in range(32)]
    ids = [req.rid for req in requests]
    return NS(rids=ids, reqs=requests, batch_size=len(ids), forward_mode=NS(is_decode=lambda: True))


def late_window(batch):
    stream = object()
    return worker.Window(batch.rids, 0, STEPS, (Event(), Event()), stream,
                         clock=iter((15, 96_000_015)).__next__, warm=WARM)


def dispatch(window, batch):
    window.policy(batch, False)
    window.enter(batch)
    window.replay(NS(size=batch.batch_size), batch)
    window.leave(NS(can_run_graph=True))


def test_late_window_uses_d512_as_unmeasured_lookahead():
    worker.validate_window(WARM, STEPS)
    with pytest.raises(ValueError):
        worker.validate_window(416, STEPS)
    batch = batch_fixture()
    window = late_window(batch)
    for ordinal in range(1, 512):
        dispatch(window, batch)
        assert len(window.start.recorded) == int(ordinal >= 416)
        assert window.end.recorded == []
    requests = {req.rid: req for req in batch.reqs}
    with pytest.raises(ValueError, match="incomplete"):
        window.report(requests)
    dispatch(window, batch)
    receipt = window.report(requests)
    assert window.start.recorded == window.end.recorded == [window.stream]
    assert (receipt["start_ordinal"], receipt["stop_ordinal_exclusive"]) == (416, 512)
    assert receipt["returned_graphs"] == 512 and receipt["real_B"] == 32


@pytest.mark.parametrize("fault", ("overlap", "actual_batch", "graph"))
def test_late_window_keeps_native_overlap_and_unpadded_graph_guards(fault):
    batch = batch_fixture()
    window = late_window(batch)
    for _ in range(WARM):
        dispatch(window, batch)
    if fault == "overlap":
        with pytest.raises(ValueError, match="serialized"):
            window.policy(batch, True)
    else:
        window.policy(batch, False)
        if fault == "actual_batch":
            with pytest.raises(ValueError, match="raw decode batch"):
                window.enter(NS(**(vars(batch) | {"batch_size": 31})))
        else:
            window.enter(batch)
            with pytest.raises(ValueError, match="unpadded wave"):
                window.replay(NS(size=33), batch)


def test_worker_rejects_wrong_forward_stream_at_late_end(monkeypatch, tmp_path):
    batch = batch_fixture()
    stream = NS(device=NS(index=0))
    current = [stream]
    cuda = NS(current_device=lambda: 0, current_stream=lambda: current[0], Event=lambda **_: Event())

    class Backend:
        def replay(self, shape_key, static_forward_batch):
            return None

    class Model:
        def forward(self, live):
            Backend().replay(NS(size=32), live)
            return NS(can_run_graph=True)

    scheduler = NS(forward_stream=stream, on_idle=lambda: None, is_disable_overlap_for_batch=lambda _: False)
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=cuda))
    monkeypatch.setenv("MM_STEADY_STEPS", str(STEPS))
    monkeypatch.setenv("MM_STEADY_WARM_STEPS", str(WARM))
    for name in ("MM_STEADY_RESIDENCY", "MM_STEADY_ARM", "HISPARSE_PD_NSYS_RANGE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(worker, "pool_capacity", lambda *_: {})
    worker.install(scheduler, batch.rids, tmp_path, NS(ModelRunner=Model), Backend, NS(tp_rank=0, tp_size=8))
    for _ in range(1, 512):
        scheduler.is_disable_overlap_for_batch(batch)
        Model().forward(batch)
    scheduler.is_disable_overlap_for_batch(batch)
    current[0] = object()
    with pytest.raises(ValueError, match="forward stream"):
        Model().forward(batch)


def test_collect_checks_configured_warm_boundary_on_every_rank(tmp_path):
    batch = batch_fixture()
    window = late_window(batch)
    for _ in range(512):
        dispatch(window, batch)
    proof = window.report({req.rid: req for req in batch.reqs})
    entries = [dict(rid=rid, first=i, length=25_000 + i, sha=str(i)) for i, rid in enumerate(batch.rids)]
    for rank in range(8):
        ready = []
        for slot, entry in enumerate(entries):
            rid = entry["rid"]
            ready.append(dict(rank=rank, event="ready", rid=rid, length=entry["length"], slot=slot, cold=True))
            dest = tmp_path / rid
            dest.mkdir(exist_ok=True)
            (dest / f"import-rank-{rank}.json").write_text(json.dumps(dict(
                rank=rank, manifest=entry["sha"], rid_sha256=sha256(rid.encode()).hexdigest(),
                rows=entry["length"], readback_layers=60, first_token=entry["first"],
            )))
        ready.append(dict(rank=rank, event="release", rids=batch.rids))
        (tmp_path / f"wave-rank-{rank}.jsonl").write_text("\n".join(map(json.dumps, ready)))
        row = dict(proof, rank=rank, gpu_uuid=f"gpu{rank}", profile_range=None,
                   capacity_at_release={}, capacity_at_end={})
        (tmp_path / f"steady-rank-{rank}.json").write_text(json.dumps(row))
    actual = steady.collect(tmp_path, entries, STEPS, "B", tp_size=8, warm=WARM)
    assert actual["warmup_steps"] == WARM
    bad_path = tmp_path / "steady-rank-7.json"
    row = json.loads(bad_path.read_bytes())
    bad_path.write_text(json.dumps(row | dict(stop_ordinal_exclusive=513)))
    with pytest.raises(ValueError, match="unmatched rank evidence"):
        steady.collect(tmp_path, entries, STEPS, "B", tp_size=8, warm=WARM)


def test_sse_uses_late_warm_and_excludes_last_lookahead_output():
    messages = []
    for total in range(1, worker.OUTPUT + 1):
        meta = dict(id="request", prompt_tokens=25_000, completion_tokens=total)
        if total == worker.OUTPUT:
            meta["finish_reason"] = {"type": "length"}
        messages.append(f"data: {json.dumps(dict(meta_info=meta, output_ids=[total]))}\n\n")
    response = BytesIO(("".join(messages) + "data: [DONE]\n\n").encode())
    results, events, metrics = steady.sglang_stream(
        response, [dict(rid="request", length=25_000)], STEPS,
        clock=iter(range(1000)).__next__, warm=WARM,
    )
    assert len(results[0]["output_ids"]) == worker.OUTPUT and events["request"][-1][0] == 512
    assert metrics["warm"] == WARM and metrics["steps"] == STEPS
    arrivals = dict(events["request"])
    assert metrics["frontier_ns"] == [arrivals[step] for step in range(415, 512)]
    assert metrics["actual_window_received_tokens"] == STEPS
    assert metrics["measured_coalesced_updates"] == 0
