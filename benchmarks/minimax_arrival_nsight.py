"""Wrap one D arrival point in a diagnostic-only ten-second Nsight capture."""

import json
import os
from pathlib import Path
from threading import Lock, Timer
import time
from unittest.mock import patch

from benchmarks import minimax_arrival_run as arrival


RANGE = "hisparse_arrival_measure"
DURATION_SECONDS = 10
NS = 1_000_000_000
MAX_TIMER_DELAY_NS = NS


class CaptureWindow:
    def __init__(self, nvtx, *, clock=time.perf_counter_ns, timer_factory=Timer):
        self.nvtx = nvtx
        self.clock = clock
        self.timer_factory = timer_factory
        self.lock = Lock()
        self.error_lock = Lock()
        self.handle = self.timer = self.error = None
        self.timer_started = False
        self.started_ns = self.end_requested_ns = self.end_completed_ns = self.closed_by = None
        self.capture_phase = None
        self.warmup_precheck_eligible = None

    def _close(self, reason):
        with self.lock:
            if self.handle is None:
                return
            handle, self.handle = self.handle, None
            self.closed_by = reason
            try:
                self.end_requested_ns = self.clock()
                self.nvtx.range_end(handle)
            except BaseException as error:
                self._record_error(error)
            finally:
                self.end_completed_ns = self.clock()

    def _record_error(self, error):
        with self.error_lock:
            self.error = (error if self.error is None else
                          BaseExceptionGroup("NVTX capture failures", [self.error, error]))

    def start(self):
        if self.started_ns is not None:
            raise RuntimeError("arrival NVTX capture has already been used")
        try:
            self.handle = self.nvtx.range_start(RANGE)
            self.started_ns = self.clock()
            self.timer = self.timer_factory(DURATION_SECONDS, lambda: self._close("timer"))
            self.timer.start()
            self.timer_started = True
        except BaseException as error:
            self._record_error(error)
            raise

    def finish(self):
        try:
            if self.timer is not None:
                self.timer.cancel()
                if self.timer_started:
                    self.timer.join()
        except BaseException as error:
            self._record_error(error)
        finally:
            self._close("offer_ended")
        if self.error is not None:
            raise self.error

    def receipt(self):
        duration = (None if self.started_ns is None or self.end_requested_ns is None
                    else self.end_requested_ns - self.started_ns)
        end_api_wall = (None if self.end_requested_ns is None or self.end_completed_ns is None
                        else self.end_completed_ns - self.end_requested_ns)
        delay = duration - DURATION_SECONDS * NS if duration is not None and self.closed_by == "timer" else None
        valid = delay is not None and 0 <= delay <= MAX_TIMER_DELAY_NS and self.error is None
        return dict(profiled=True, range=RANGE, requested_seconds=DURATION_SECONDS,
                    capture_phase=self.capture_phase,
                    warmup_precheck_eligible=self.warmup_precheck_eligible,
                    started_ns=self.started_ns, end_requested_ns=self.end_requested_ns,
                    end_completed_ns=self.end_completed_ns, duration_ns=duration,
                    end_api_wall_ns=end_api_wall, duration_scope="host_nvtx_request_window",
                    actual_capture_duration_source="nsight_trace",
                    timer_delay_ns=delay, max_timer_delay_ns=MAX_TIMER_DELAY_NS,
                    closed_by=self.closed_by, valid_window=valid,
                    error_type=type(self.error).__name__ if self.error is not None else None)


def wrap_offer(offer, window):
    def profiled_offer(*args, warmup_gate=None, **kwargs):
        if warmup_gate is None:
            return offer(*args, **kwargs)

        def gate(timing):
            outcome = warmup_gate(timing)
            if type(outcome) is not dict or type(outcome.get("eligible")) is not bool:
                raise ValueError("diagnostic capture needs the original boolean warmup qualification")
            # The overloaded import/scheduler path is precisely what needs a
            # trace when pressure qualification fails. Preserve the original
            # outcome: a rejection still stops offers and enters bounded drain.
            # Never relabel the resulting drain trace as measured steady work.
            window.warmup_precheck_eligible = outcome["eligible"]
            window.capture_phase = "measured_offer" if outcome["eligible"] else "precheck_rejected_drain"
            window.start()
            return outcome

        try:
            result = offer(*args, warmup_gate=gate, **kwargs)
        except BaseException as offer_error:
            try:
                window.finish()
            except BaseException as timer_error:
                if timer_error is offer_error:
                    raise
                raise BaseExceptionGroup("arrival and NVTX capture both failed",
                                         [offer_error, timer_error]) from None
            raise
        window.finish()
        return result

    return profiled_offer


def run(args, runner, *, original_run=None, window=None):
    if (not args.execute or args.arm != "D" or args.series != "D"
            or len(args.rates) != 1 or args.measure_seconds < DURATION_SECONDS):
        raise ValueError("Nsight arrival requires one executed automatic D rate and at least ten seconds")
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("Nsight arrival requires a new output directory")
    if window is None:
        from torch.cuda import nvtx

        window = CaptureWindow(nvtx)
    original_run = arrival.run if original_run is None else original_run
    original_write = arrival.write
    original_prepare = arrival.prepare

    def prepare(*args, **kwargs):
        state = original_prepare(*args, **kwargs)
        env = dict(state["env"])
        probe = Path(__file__).with_name("minimax_arrival_diagnostic_probe")
        env["PYTHONPATH"] = str(probe) + os.pathsep + env.get("PYTHONPATH", "")
        env["MM_ARRIVAL_DIAGNOSTIC"] = "1"
        return dict(state, env=env)

    def write(path, value):
        name = path.name
        if name == "arrival-plan.json":
            value = dict(value, profiled=True, nsight_capture=window.receipt())
        if name in ("arrival-complete.json", "arrival-incomplete.json", "summary.json"):
            value = dict(value, profiled=True, nsight_capture=window.receipt())
            path = path.with_name(f"{path.stem}-profiled.json")
        if name in ("arrival-pressure-evidence.json", "arrival-pressure-eligible-prefix.json"):
            # Keep the outcome for diagnostics, but reject it as a clean control reference.
            value = dict(value, profiled=True, source_series="D-profiled")
        return original_write(path, value)

    execution_error_type = None
    try:
        with patch.multiple(arrival, offer=wrap_offer(arrival.offer, window), write=write, prepare=prepare):
            return original_run(args, runner)
    except BaseException as error:
        execution_error_type = type(error).__name__
        raise
    finally:
        if out.is_dir():
            with (out / "arrival-nsight-capture.json").open("x", encoding="utf-8") as handle:
                json.dump(dict(window.receipt(), execution_error_type=execution_error_type), handle, indent=2)


def main():
    original_run = arrival.run
    with patch.object(arrival, "run", lambda args, runner: run(args, runner, original_run=original_run)):
        arrival.main()


if __name__ == "__main__":
    main()
