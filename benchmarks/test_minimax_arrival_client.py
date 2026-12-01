import io
import json

import pytest
from concurrent.futures import Future

from benchmarks import minimax_arrival_client as client
from benchmarks.minimax_arrival_client import add_server_evidence, consume


def wire(updates):
    return io.BytesIO(b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in updates)
                      + b"data: [DONE]\n\n")


def update(total, ids, final=False):
    return dict(output_ids=ids, meta_info=dict(id="r", prompt_tokens=25000,
                completion_tokens=total, finish_reason={"type": "length"} if final else None))


def test_boundary_excluded_and_coalesced_updates_kept():
    events = []
    times = iter([1, 2, 3, 4])
    result = consume(wire([update(1, [7]), update(4, [8, 9, 10]),
                           update(513, [7, 8, 9, 10] + [11] * 509, True)]),
                     "r", 25000, 7, events, clock=lambda: next(times))
    assert len(result) == 513
    assert events == [[2, 3], [3, 512]]


def test_changed_prefix_and_boundary_fail():
    with pytest.raises(ValueError, match="prefix"):
        consume(wire([update(2, [7, 8]), update(3, [7, 9, 10])]), "r", 25000, 7, [])
    with pytest.raises(ValueError, match="boundary"):
        consume(wire([update(1, [8])]), "r", 25000, 7, [])


def test_real_samples_keep_pending_and_receive_boundary():
    trace = dict(requests=[dict(transport_rid="r", scheduled_ns=10, sent_ns=20, received_ns=None)])
    rows = [dict(event="sample", time_ns=15, active=0, server_queued=0),
            dict(event="received", time_ns=22, rid="r"),
            dict(event="sample", time_ns=25, active=1, server_queued=0)]
    add_server_evidence(trace, rows)
    assert trace["requests"][0]["received_ns"] == 22
    assert [r["client_pending"] for r in trace["samples"]] == [1, 0]


def test_executor_backlog_never_dispatches_during_drain(monkeypatch, tmp_path):
    now = 0

    def sleep(seconds):
        nonlocal now
        now += round(seconds * client.NS)

    class LateExecutor:
        def __init__(self, max_workers):
            pass

        def submit(self, work, *args):
            sleep(2)
            future = Future()
            future.set_result(work(*args))
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(client.time, "sleep", sleep)
    monkeypatch.setattr(client, "ThreadPoolExecutor", LateExecutor)
    monkeypatch.setattr(client, "telemetry", lambda _: [])
    monkeypatch.setattr(client, "urlopen", lambda *_args, **_kwargs: pytest.fail("sent during drain"))
    plan = dict(decode_tokens=512, target_rps=1, phases=[
        dict(name="measured", start_s=0, end_s=1),
        dict(name="drain", start_s=1, end_s=5),
    ], arrivals=[dict(at_s=0, transport_rid="r", source_rid="s")])
    trace = client.run("http://localhost", plan, {"s": [1]}, {"s": 9}, arm="A",
                       events_file=None, out=tmp_path / "output", clock=lambda: now)
    assert trace["requests"][0]["sent_ns"] is None
    assert trace["requests"][0]["dispatch_lag_ns"] is None
    assert trace["planned_requests"] == 1
    assert trace["successful_requests"] == 0


@pytest.mark.parametrize("workers", [True, 1024.0, 0, 2049, 256])
def test_reject_insufficient_or_invalid_worker_capacity_before_offer(tmp_path, workers):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="HTTP worker capacity"):
        client.run("http://localhost", dict(arrivals=[None] * 300), {}, {}, arm="D",
                   events_file=None, out=output, workers=workers)
    assert not output.exists()


def test_full_worker_budget_dispatches_through_held_http_streams(monkeypatch, tmp_path):
    now = 0
    count = 960
    submitted = []

    def sleep(seconds):
        nonlocal now
        now += round(seconds * client.NS)

    class HeldExecutor:
        def __init__(self, max_workers):
            assert max_workers == 1024
            self.futures = []

        def submit(self, work, row, ordinal):
            assert len(self.futures) == ordinal
            assert all(not future.done() for future in self.futures)
            # Start each worker inline and keep prior slots occupied until the
            # offer ends. No real sockets or 960 OS threads are needed.
            sleep(0.001)
            assert work(row, ordinal) is None
            future = Future()
            self.futures.append(future)
            if len(self.futures) == count:
                for pending in self.futures:
                    pending.set_result(None)
            return future

        def shutdown(self, **kwargs):
            pass

    def urlopen(request, **_kwargs):
        submitted.append((json.loads(request.data)["rid"], now))
        return io.BytesIO()

    monkeypatch.setattr(client.time, "sleep", sleep)
    monkeypatch.setattr(client, "ThreadPoolExecutor", HeldExecutor)
    monkeypatch.setattr(client, "telemetry", lambda _: [])
    monkeypatch.setattr(client, "urlopen", urlopen)
    monkeypatch.setattr(client, "consume", lambda *_a, **_kw: [])
    plan = dict(decode_tokens=512, target_rps=2, phases=[
        dict(name="measured", start_s=0, end_s=480),
        dict(name="drain", start_s=480, end_s=1080),
    ], arrivals=[dict(at_s=i / 2, transport_rid=f"r{i}", source_rid="s") for i in range(count)])
    trace = client.run("http://localhost", plan, {"s": [1]}, {"s": 9}, arm="D",
                       events_file=None, out=tmp_path / "output", clock=lambda: now)
    assert trace["http_workers"] == 1024
    assert trace["successful_requests"] == trace["planned_requests"] == count
    assert submitted == [(row["transport_rid"], row["scheduled_ns"] + 1_000_000)
                         for row in trace["requests"]]
    assert all(row["dispatch_lag_ns"] == 1_000_000 for row in trace["requests"])


def test_executor_start_failure_preserves_trace_and_unsent_suffix(monkeypatch, tmp_path):
    now = 0

    def sleep(seconds):
        nonlocal now
        now += round(seconds * client.NS)

    class FailingExecutor:
        def __init__(self, max_workers):
            pass

        def submit(self, work, row, ordinal):
            if ordinal == 1:
                raise RuntimeError("private executor exception text")
            work(row, ordinal)
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self, **kwargs):
            pass

    monkeypatch.setattr(client.time, "sleep", sleep)
    monkeypatch.setattr(client, "ThreadPoolExecutor", FailingExecutor)
    monkeypatch.setattr(client, "telemetry", lambda _: [])
    monkeypatch.setattr(client, "urlopen", lambda *_a, **_kw: io.BytesIO())
    monkeypatch.setattr(client, "consume", lambda *_a, **_kw: [])
    plan = dict(decode_tokens=512, target_rps=1, phases=[
        dict(name="measured", start_s=0, end_s=3),
        dict(name="drain", start_s=3, end_s=5),
    ], arrivals=[dict(at_s=i, transport_rid=f"r{i}", source_rid="s") for i in range(3)])
    out = tmp_path / "output"
    trace = client.run("http://localhost", plan, {"s": [1]}, {"s": 9}, arm="D",
                       events_file=None, out=out, clock=lambda: now)
    assert trace["dispatch_failure"] == {"error_type": "RuntimeError", "ordinal": 1}
    assert not trace["drained"] and not trace["precheck_skipped"]
    assert [row["sent_ns"] for row in trace["requests"]] == [0, None, None]
    raw = (out / "private-trace.json").read_text()
    assert "private executor exception text" not in raw


@pytest.mark.parametrize("eligible", [False, True])
def test_warmup_gate_preserves_plan_and_stops_before_first_measured(monkeypatch, tmp_path, eligible):
    now = 0
    sent = []
    checks = []

    def sleep(seconds):
        nonlocal now
        now += round(seconds * client.NS)

    class ImmediateExecutor:
        def __init__(self, max_workers):
            pass

        def submit(self, work, *args):
            future = Future()
            future.set_result(work(*args))
            return future

        def shutdown(self, **kwargs):
            pass

    def urlopen(request, **_kwargs):
        rid = json.loads(request.data)["rid"]
        sent.append(rid)
        message = update(513, [9] + [11] * 512, True)
        message["meta_info"].update(id=rid, prompt_tokens=1)
        return wire([message])

    def gate(context):
        checks.append(context)
        assert sent == ["warm"]
        return dict(eligible=eligible, reason="test-precheck")

    monkeypatch.setattr(client.time, "sleep", sleep)
    monkeypatch.setattr(client, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(client, "telemetry", lambda _: [])
    monkeypatch.setattr(client, "urlopen", urlopen)
    phases = [dict(name="warmup", start_s=0, end_s=2),
              dict(name="measured", start_s=2, end_s=122),
              dict(name="drain", start_s=122, end_s=127)]
    plan = dict(decode_tokens=512, target_rps=1, phases=phases, arrivals=[
        dict(at_s=0, transport_rid="warm", source_rid="s"),
        dict(at_s=2.5, transport_rid="measured1", source_rid="s"),
        dict(at_s=3.5, transport_rid="measured2", source_rid="s"),
    ])
    trace = client.run("http://localhost", plan, {"s": [1]}, {"s": 9}, arm="D",
                       events_file=None, out=tmp_path / "output", clock=lambda: now,
                       warmup_gate=gate)
    assert checks == [dict(origin_ns=0, measurement_boundary_ns=2 * client.NS,
                           current_time_ns=2 * client.NS)]
    assert trace["precheck_skipped"] is not eligible
    assert trace["precheck_receipt"] == dict(eligible=eligible, reason="test-precheck")
    assert trace["offer"]["end_ns"] == 122 * client.NS
    assert trace["planned_requests"] == 3
    assert trace["drained"]
    if eligible:
        assert sent == ["warm", "measured1", "measured2"]
        assert trace["effective_offer_end_ns"] == 122 * client.NS
        assert now >= 122 * client.NS
    else:
        assert sent == ["warm"]
        assert trace["effective_offer_end_ns"] == 2 * client.NS
        assert trace["effective_drain_deadline_ns"] == 7 * client.NS
        assert trace["frozen_plan"] == plan
        assert all(row["sent_ns"] is None for row in trace["requests"][1:])
        assert now < 3 * client.NS
