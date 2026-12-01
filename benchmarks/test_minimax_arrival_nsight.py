import json
from types import SimpleNamespace as NS

import pytest

from benchmarks import minimax_arrival_nsight as probe


class FakeTimer:
    def __init__(self, seconds, callback):
        assert seconds == 10
        self.callback = callback
        self.started = self.cancelled = self.joined = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def join(self):
        assert self.started
        self.joined = True


def setup(*, fail=False):
    timestamps = NS(now=123)
    calls = []

    def end(handle):
        assert handle == 41
        calls.append("end")
        if fail:
            raise RuntimeError("NVTX close failed")

    nvtx = NS(range_start=lambda name: calls.append(name) or 41, range_end=end)
    window = probe.CaptureWindow(nvtx, clock=lambda: timestamps.now, timer_factory=FakeTimer)
    return window, timestamps, calls


@pytest.mark.parametrize("gate_eligible", [None, False, True])
def test_gate_keeps_original_outcome_and_captures_only_eligible_measurement(gate_eligible):
    window, timestamps, calls = setup()
    timing = {"measurement_boundary_ns": 123}
    receipt = dict(eligible=gate_eligible)
    original_result = {"original": True}

    def offer(*, warmup_gate=None):
        if warmup_gate is not None:
            assert calls == []
            assert warmup_gate(timing) is receipt
            if gate_eligible is not None:
                assert calls == [probe.RANGE]
                timestamps.now += 10 * probe.NS
                window.timer.callback()
        return original_result

    wrapped = probe.wrap_offer(offer, window)
    kwargs = {} if gate_eligible is None else {"warmup_gate": lambda metadata: receipt}
    assert wrapped(**kwargs) is original_result
    assert window.receipt()["valid_window"] is (gate_eligible is not None)
    assert calls == ([probe.RANGE, "end"] if gate_eligible is not None else [])
    assert window.receipt()["warmup_precheck_eligible"] is gate_eligible
    assert window.receipt()["capture_phase"] == (
        None if gate_eligible is None else "measured_offer" if gate_eligible else "precheck_rejected_drain")


def test_early_exit_closes_handle_once_and_timer_exception_reaches_caller():
    window, timestamps, calls = setup()
    window.start()
    timestamps.now += 3 * probe.NS
    window.finish()
    window.timer.callback()
    assert calls == [probe.RANGE, "end"]
    assert window.timer.cancelled and window.timer.joined
    assert window.receipt()["duration_ns"] == 3 * probe.NS
    assert window.receipt()["closed_by"] == "offer_ended"
    assert not window.receipt()["valid_window"]

    failed, _, _ = setup(fail=True)

    def offer(*, warmup_gate):
        warmup_gate({})
        failed.timer.callback()
        return {"ordinary_outcome": True}

    with pytest.raises(RuntimeError, match="NVTX close failed"):
        probe.wrap_offer(offer, failed)(warmup_gate=lambda _: {"eligible": True})
    assert failed.receipt()["error_type"] == "RuntimeError"


def test_late_timer_keeps_host_timestamps_but_invalidates_window():
    window, timestamps, calls = setup()
    window.start()
    timestamps.now += 12 * probe.NS
    window.timer.callback()
    window.finish()
    receipt = window.receipt()
    assert calls == [probe.RANGE, "end"]
    assert receipt["started_ns"] == 123
    assert receipt["end_requested_ns"] == receipt["end_completed_ns"] == 123 + 12 * probe.NS
    assert receipt["timer_delay_ns"] == 2 * probe.NS
    assert not receipt["valid_window"]


def test_nvtx_api_teardown_is_not_counted_as_timer_delay():
    window, timestamps, calls = setup()
    end = window.nvtx.range_end

    def delayed_end(handle):
        end(handle)
        timestamps.now += 1_081_000_000

    window.nvtx.range_end = delayed_end
    window.start()
    timestamps.now += 10 * probe.NS
    window.timer.callback()
    window.finish()
    receipt = window.receipt()
    assert calls == [probe.RANGE, "end"]
    assert receipt["valid_window"]
    assert receipt["duration_ns"] == 10 * probe.NS
    assert receipt["timer_delay_ns"] == 0
    assert receipt["end_api_wall_ns"] == 1_081_000_000
    assert receipt["end_completed_ns"] - receipt["end_requested_ns"] == 1_081_000_000
    assert receipt["actual_capture_duration_source"] == "nsight_trace"


@pytest.mark.parametrize("operation", ["start", "join"])
def test_timer_lifecycle_error_still_closes_nvtx_range(operation):
    window, _, calls = setup()

    class BrokenTimer(FakeTimer):
        pass

    def fail(self):
        raise RuntimeError(f"timer {operation} failed")

    setattr(BrokenTimer, operation, fail)
    window.timer_factory = BrokenTimer

    def offer(*, warmup_gate):
        warmup_gate({})
        return {"ordinary_outcome": True}

    with pytest.raises(RuntimeError, match=f"timer {operation} failed"):
        probe.wrap_offer(offer, window)(warmup_gate=lambda _: {"eligible": True})
    assert calls == [probe.RANGE, "end"]
    assert window.receipt()["error_type"] == "RuntimeError"
    assert not window.receipt()["valid_window"]


def test_diagnostic_run_keeps_outputs_out_of_clean_paths(tmp_path, monkeypatch):
    out = tmp_path / "new"
    args = NS(execute=True, series="D", arm="D", rates=[1.5], out=out, measure_seconds=120)
    window, _, _ = setup()
    original_env = {"PYTHONPATH": "/normal/probe:/normal/runtime"}
    monkeypatch.setattr(probe.arrival, "prepare", lambda *args: dict(env=original_env))

    def original_run(args, _runner):
        state = probe.arrival.prepare(args, _runner)
        assert state["env"]["MM_ARRIVAL_DIAGNOSTIC"] == "1"
        assert "minimax_arrival_diagnostic_probe" in state["env"]["PYTHONPATH"]
        assert state["env"]["PYTHONPATH"].endswith(original_env["PYTHONPATH"])
        assert "MM_ARRIVAL_DIAGNOSTIC" not in original_env
        args.out.mkdir()
        probe.arrival.write(out / "arrival-plan.json", {"rates": [1.5]})
        probe.arrival.write(out / "summary.json", {"stable": True})
        probe.arrival.write(out / "arrival-pressure-evidence.json", {"eligible_rates": [1.5]})
        return "original outcome"

    assert probe.run(args, None, original_run=original_run, window=window) == "original outcome"
    assert not (out / "summary.json").exists()
    summary = json.loads((out / "summary-profiled.json").read_text())
    assert summary["stable"] and summary["profiled"]
    plan = json.loads((out / "arrival-plan.json").read_text())
    assert plan["profiled"] and plan["nsight_capture"]["range"] == probe.RANGE
    reference = json.loads((out / "arrival-pressure-evidence.json").read_text())
    assert reference["source_series"] == "D-profiled" and reference["eligible_rates"] == [1.5]
    assert not json.loads((out / "arrival-nsight-capture.json").read_text())["valid_window"]
    with pytest.raises(FileExistsError):
        probe.run(args, None, original_run=original_run, window=window)
