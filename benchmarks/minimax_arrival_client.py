"""Open-loop HTTP arrivals to a qualified, preloaded virtual-PD decode service.

This client does not turn fixed-batch timing into an arrival-rate result. All
requests, including late or unfinished ones, stay in the private trace.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen

from benchmarks.sglang_stream_client import sse_data

NS = 1_000_000_000
LEGACY_HTTP_WORKERS = 256
DEFAULT_HTTP_WORKERS = 1024
MAX_HTTP_WORKERS = 2048


def validate_http_workers(workers, *, planned_requests=0):
    if type(workers) is not int or not 1 <= workers <= MAX_HTTP_WORKERS:
        raise ValueError(f"arrival HTTP worker capacity must be an integer from 1 to {MAX_HTTP_WORKERS}")
    if workers < planned_requests:
        raise ValueError(f"arrival HTTP worker capacity {workers} cannot cover all {planned_requests} planned requests")
    return workers


def consume(response, rid, prompt_tokens, boundary, events, *, clock=time.perf_counter_ns,
            record_event=None):
    count, ids, finished, done = 0, [], False, False
    for wire in sse_data(response):
        now = clock()
        if wire == "[DONE]":
            done = True
            break
        update = json.loads(wire)
        if isinstance(update, list):
            if len(update) != 1:
                raise ValueError("single arrival received several requests")
            update = update[0]
        if update.get("error"):
            raise ValueError("service rejected an arrival")
        meta = update["meta_info"]
        total, part = meta["completion_tokens"], update["output_ids"]
        if (meta["id"] != rid or meta["prompt_tokens"] != prompt_tokens
                or type(total) is not int or not count <= total <= 513
                or not isinstance(part, list)
                or any(type(token) is not int or token < 0 for token in part)):
            raise ValueError("arrival identity or cumulative token count differs")
        if len(part) == total:
            if part[:count] != ids:
                raise ValueError("service changed an already delivered prefix")
            ids = part
        elif len(part) == total - count:
            ids.extend(part)
        else:
            raise ValueError("ambiguous cumulative/incremental output IDs")
        if ids and ids[0] != boundary:
            raise ValueError("P boundary differs from the sealed source")
        if total > count:
            if finished:
                raise ValueError("output after request completion")
            if total > 1:
                (record_event or events.append)([now, total - 1])
            count = total
        if meta.get("finish_reason") is not None:
            reason = meta["finish_reason"]
            kind = reason.get("type") if isinstance(reason, dict) else reason
            if kind != "length" or total != 513:
                raise ValueError("arrival did not complete its fixed 512 D tokens")
            finished = True
    if not done or not finished or len(ids) != 513:
        raise ValueError("incomplete arrival SSE stream")
    return ids


def telemetry(path):
    rows = []
    raw = Path(path).read_bytes()
    for line in raw.splitlines(keepends=True):
        if line.endswith(b"\n"):
            rows.append(json.loads(line))
    return rows


def add_server_evidence(trace, rows):
    """Join real same-host monotonic receipts; do not synthesize queue samples."""
    by_rid = {row["transport_rid"]: row for row in trace["requests"]}
    samples = []
    for row in rows:
        event, stamp = row.get("event"), row.get("time_ns")
        if type(stamp) is not int or stamp < 0:
            raise ValueError("invalid worker monotonic receipt")
        if event == "received" and row["rid"] in by_rid:
            request = by_rid[row["rid"]]
            if request["received_ns"] is not None:
                raise ValueError("duplicate scheduler receipt for a live RID")
            request["received_ns"] = stamp
        if event == "sample":
            pending = sum(r["scheduled_ns"] <= stamp and
                          (r["sent_ns"] is None or r["sent_ns"] > stamp)
                          for r in trace["requests"])
            samples.append(dict(time_ns=stamp, active=row["active"],
                                server_queued=row["server_queued"], client_pending=pending))
    trace["samples"] = samples
    trace["server_receive_boundary"] = "native_scheduler_received_on_same_host_monotonic_clock"
    return trace


def run(url, plan, source_ids, first_tokens, *, arm, events_file, out,
        workers=DEFAULT_HTTP_WORKERS, response_timeout=600, clock=time.perf_counter_ns, warmup_gate=None):
    """Offer the frozen schedule, optionally stopping after a warmup precheck."""
    if arm not in ("A", "D", "R"):
        raise ValueError("invalid arrival arm")
    validate_http_workers(workers, planned_requests=len(plan["arrivals"]))
    if plan["decode_tokens"] != 512:
        raise ValueError("this comparison requires 512 fresh decode outputs")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    offers = [phase for phase in plan["phases"] if phase["name"] != "drain"]
    end_s = max(phase["end_s"] for phase in offers)
    drain_s = max(phase["end_s"] for phase in plan["phases"]) - end_s
    origin = clock()
    offer_end = origin + round(end_s * NS)
    effective_offer_end = offer_end
    drain_ns = round(drain_s * NS)
    deadline = offer_end + drain_ns
    measured = next(phase for phase in offers if phase["name"] == "measured")
    measurement_boundary = origin + round(measured["start_s"] * NS)
    gate_receipt = None
    precheck_skipped = False
    requests = [dict(transport_rid=row["transport_rid"], source_rid=row["source_rid"],
                     scheduled_ns=origin + round(row["at_s"] * NS), sent_ns=None,
                     dispatch_lag_ns=None, received_ns=None, completed_ns=None, events=[], successful=False)
                for row in plan["arrivals"]]
    lock = threading.Lock()
    outputs, futures = {}, []
    executor = None
    dispatch_failure = None

    def stop_offers():
        nonlocal effective_offer_end, deadline
        with lock:
            effective_offer_end = min(clock(), offer_end)
            deadline = effective_offer_end + drain_ns

    def one(row, ordinal):
        source, rid = row["source_rid"], row["transport_rid"]

        def record_event(event):
            with lock:
                if event[0] <= deadline:
                    row["events"].append(event)

        try:
            ids = source_ids[source]
            body = dict(input_ids=ids, rid=rid, bootstrap_host="2.2.2.2",
                        bootstrap_room=2_000_000 + ordinal,
                        sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=513),
                        stream=True, return_logprob=False)
            request = Request(url.rstrip("/") + "/generate", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with lock:
                now = clock()
                if now >= effective_offer_end:
                    return
                row.update(sent_ns=now, dispatch_lag_ns=now - row["scheduled_ns"])
            with urlopen(request, timeout=response_timeout) as response:
                result = consume(response, rid, len(ids), first_tokens[source], row["events"],
                                 clock=clock, record_event=record_event)
            with lock:
                now = clock()
                if now <= deadline:
                    row.update(completed_ns=now, successful=True)
                    outputs[rid] = result
        except Exception as error:
            with lock:
                # Exception strings can contain a prompt or response. Keep only its type.
                now = clock()
                if now <= deadline:
                    row.update(failed_ns=now, error_type=type(error).__name__)

    try:
        try:
            executor = ThreadPoolExecutor(max_workers=workers)
        except (RuntimeError, OSError) as error:
            dispatch_failure = dict(error_type=type(error).__name__, ordinal=0)
            stop_offers()
        for ordinal, row in enumerate(requests):
            if executor is None:
                break
            planned = plan["arrivals"][ordinal]
            if (warmup_gate is not None and gate_receipt is None
                    and planned["at_s"] >= measured["start_s"]):
                remaining = (measurement_boundary - clock()) / NS
                if remaining > 0:
                    time.sleep(remaining)
                receipt = warmup_gate(dict(origin_ns=origin, measurement_boundary_ns=measurement_boundary,
                                           current_time_ns=clock()))
                if type(receipt) is not dict or type(receipt.get("eligible")) is not bool:
                    raise ValueError("warmup gate must return a receipt with a boolean eligible field")
                gate_receipt = json.loads(json.dumps(receipt, allow_nan=False))
                if not gate_receipt["eligible"]:
                    stop_offers()
                    precheck_skipped = True
                    break
            remaining = (row["scheduled_ns"] - clock()) / NS
            if remaining > 0:
                time.sleep(remaining)
            try:
                futures.append(executor.submit(one, row, ordinal))
            except (RuntimeError, OSError) as error:
                dispatch_failure = dict(error_type=type(error).__name__, ordinal=ordinal)
                stop_offers()
                break
        while clock() < effective_offer_end or (not all(f.done() for f in futures) and clock() < deadline):
            time.sleep(0.05)
        drained = dispatch_failure is None and all(f.done() for f in futures)
        # A real post-window sample closes the observation; never copy a sample forward.
        time.sleep(0.3)
        with lock:
            trace = dict(schema="minimax-arrival-trace-v1", arm=arm,
                         target_rps=plan["target_rps"], decode_only=True,
                         boundary_tokens_excluded=True, decode_tokens_per_request=512,
                         offer=dict(start_ns=origin, end_ns=offer_end),
                         measured=dict(start_ns=measurement_boundary,
                                       end_ns=origin + round(measured["end_s"] * NS)),
                         planned_requests=len(plan["arrivals"]),
                         http_workers=workers,
                         precheck_skipped=precheck_skipped, precheck_receipt=gate_receipt,
                         effective_offer_end_ns=effective_offer_end, effective_drain_deadline_ns=deadline,
                         requests=json.loads(json.dumps(requests)), samples=[], drained=drained)
            if precheck_skipped:
                trace["frozen_plan"] = plan
            if dispatch_failure is not None:
                trace["dispatch_failure"] = dispatch_failure
            private_outputs = dict(outputs)
        add_server_evidence(trace, telemetry(events_file))
        trace["successful_requests"] = sum(row["successful"] for row in trace["requests"])
        trace["failed_requests"] = sum("failed_ns" in row for row in trace["requests"])
        (root / "private-trace.json").write_text(json.dumps(trace), encoding="utf-8")
        (root / "private-outputs.json").write_text(json.dumps(private_outputs), encoding="utf-8")
        return trace
    finally:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

