"""Opt-in CPU main-KV preparation behind the native fake-transfer poll gate.

Only the copy closure runs off the scheduler thread. Native poll MIN-reduction,
index import, event completion, TP commit and first-token publication are retained.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from benchmarks.minimax_arrival_pending import PendingCopies, PendingKey
from benchmarks.minimax_arrival_worker import digest, entry, read_pinned


UTILS_SHA = "2354e8b3cb804b45e7ea4a03301e7459a0a8daf7b8bddbf0e48437630291ed03"


@dataclass
class Job:
    key: PendingKey
    request: object
    decode_request: object
    ticket: object


class CpuImports:
    def __init__(self, queue, worker, *, max_outstanding=4):
        self.queue, self.worker = queue, worker
        self.max_outstanding = max_outstanding
        self.pending = PendingCopies(max_outstanding)
        self.jobs, self.generations, self.errors = {}, {}, {}
        self.started = self.completed = self.cancelled = 0
        import torch
        self.scheduler_threads = dict(intraop_threads=torch.get_num_threads(),
                                      affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)

    def _emit(self, event, **fields):
        try:
            self.worker.emit(event, **fields)
            return True
        except Exception:
            # Poll must still reach the native TP vote. A missing success
            # receipt is treated as a failed request, never successful import.
            return False

    def _check_owner(self, job, dreq):
        q = dreq.req
        if (job.request is not q or job.decode_request is not dreq
                or job.key.rid != q.rid or job.key.slot != q.kv.req_pool_idx):
            raise RuntimeError("pending CPU import changed its native request/slot owner")

    def prepare(self, dreq):
        q, s = dreq.req, self.queue.scheduler
        if q.rid in self.errors:
            raise RuntimeError("this CPU import has previously failed")
        if q.rid in self.jobs:
            self._check_owner(self.jobs[q.rid], dreq)
            return self.jobs[q.rid]
        # Do not prepare CPU row snapshots or tensors for an unbounded queue.
        if len(self.pending) >= self.max_outstanding:
            return None
        e = entry(q.rid)
        n, slot = len(q.origin_input_ids), q.kv.req_pool_idx
        c = s.hisparse_coordinator
        if (dreq.is_rebootstrap or dreq.host_staged or not self.queue.spec_algorithm.is_none()
                or q.output_ids or q.return_sampling_mask or q.rid in self.worker.committed
                or (q.return_logprob and q.logprob.top_logprobs_num)
                or not q.kv.kv_allocated_len == q.kv.kv_committed_len == n == e["length"]
                or not c.is_m3_hisparse or c.skip_io or c.device_buffer_size != 4096 or c.page_size != 128
                or (not e["qualification"] and not self.worker.qualified)):
            raise ValueError("asynchronous CPU import requires fresh native MiniMax fake-transfer allocation")
        rows = c.req_to_host_pool[slot, :n].cpu()
        ticket = self.worker.cache.prepare_cpu_main(e, self.queue.tp_rank, list(q.origin_input_ids),
                                                     c.mem_pool_host, rows, readback=e["qualification"])
        generation = self.generations.get(slot, -1) + 1
        key = PendingKey(q.rid, slot, generation)
        if not self.pending.submit(key, ticket.copy):
            return None
        job = Job(key, q, dreq, ticket)
        self.jobs[q.rid] = job
        self.generations[slot] = generation
        self.started += 1
        if not self._emit("cpu_import_started", rid_sha256=digest(q.rid.encode()), slot=slot, generation=generation):
            raise RuntimeError("CPU import start telemetry failed")
        return job

    def ready(self, dreq):
        job = self.prepare(dreq)
        return job is not None and self.pending.poll(job.key)

    def fail(self, dreq, error):
        self.errors[dreq.req.rid] = type(error).__name__
        try:
            self.settle_request(dreq.req)
        except Exception as cleanup_error:
            # settle_request waits the original lease even on an owner mismatch
            # and raises only after its writer has ended.
            self.errors[dreq.req.rid] += ":" + type(cleanup_error).__name__
        self._emit("cpu_import_failed", rid_sha256=digest(dreq.req.rid.encode()),
                   error=self.errors[dreq.req.rid])

    def claim(self, dreq):
        job = self.jobs[dreq.req.rid]
        self._check_owner(job, dreq)
        result = self.pending.claim(job.key)
        del self.jobs[dreq.req.rid]
        if result is not job.ticket:
            raise RuntimeError("CPU import returned a foreign ticket")
        self.completed += 1
        if self.completed == 1 and not self._emit("cpu_import_thread_configuration",
                                                 scheduler=self.scheduler_threads,
                                                 executor=getattr(result, "execution", None)):
            raise RuntimeError("CPU import executor telemetry failed")
        if not self._emit("cpu_import_ready", rid_sha256=digest(dreq.req.rid.encode()), slot=job.key.slot,
                          generation=job.key.generation,
                          copy_ns=(getattr(result, "execution", None) or {}).get("copy_ns")):
            raise RuntimeError("CPU import ready telemetry failed")
        return result

    def settle_request(self, q):
        job = self.jobs.get(q.rid)
        if job is None:
            return
        owner_changed = job.request is not q or job.key.slot != q.kv.req_pool_idx
        try:
            if job.key in self.pending:
                self.pending.settle(job.key)
        except Exception as error:
            # Execution errors are already failures, but only a finished writer
            # may be discarded. Interrupted waits retain ownership and re-raise.
            if job.key in self.pending:
                raise
            self.errors[q.rid] = type(error).__name__
            self._emit("cpu_import_settled_error", rid_sha256=digest(q.rid.encode()),
                       error=type(error).__name__)
        del self.jobs[q.rid]
        self.cancelled += 1
        if owner_changed:
            raise RuntimeError("attempted release of a different pending CPU slot owner")

    def close(self):
        self.pending.shutdown()


class ReceiverGate:
    def __init__(self, receiver, dreq, imports, states, *, eligible=True):
        self.receiver, self.dreq, self.imports, self.states = receiver, dreq, imports, states
        self.eligible = eligible

    def __getattr__(self, name):
        return getattr(self.receiver, name)

    def poll(self):
        try:
            state = self.receiver.poll()
            if state == self.states.Failed:
                self.imports.settle_request(self.dreq.req)
                return state
            if state != self.states.Success:
                return state
            if not self.eligible:
                return self.states.Transferring
            return self.states.Success if self.imports.ready(self.dreq) else self.states.Transferring
        except Exception as error:
            self.imports.fail(self.dreq, error)
            return self.states.Failed


def install(queue, worker):
    """Only called after the pinned scheduler and all-source CPU bank exist."""
    if not worker.cfg.get("async_cpu_main", False) or not queue.scheduler.enable_hisparse:
        return None
    from sglang.srt.disaggregation import utils
    from sglang.srt.disaggregation.base import KVPoll
    read_pinned(Path(utils.__file__), UTILS_SHA)
    if (queue.enable_staging or queue.enable_host_receive or queue.scheduler.enable_decode_hicache
            or not queue.spec_algorithm.is_none()
            or not int(KVPoll.Failed) < int(KVPoll.Transferring) < int(KVPoll.Success)):
        raise ValueError("CPU import gate only supports pinned fake MiniMax transfers without staging/HiCache/speculation")
    imports = CpuImports(queue, worker)
    native_pollers, native_release, native_deferred = queue._pollers, queue._release_request, queue._do_release
    coordinator = queue.scheduler.hisparse_coordinator
    native_finished = coordinator.request_finished

    def pollers():
        receivers = native_pollers()
        if len(receivers) != len(queue.queue):
            raise RuntimeError("native receiver order changed")
        # Same native queue prefix on every rank: differing local readiness must
        # not fill the bounded queue with disjoint request sets and deadlock.
        return [ReceiverGate(receiver, dreq, imports, KVPoll, eligible=i < imports.max_outstanding)
                if dreq.req.rid in worker.cfg["transport"] and utils._is_fake_transfer(dreq.req)
                else receiver for i, (receiver, dreq) in enumerate(zip(receivers, queue.queue, strict=True))]

    def release(dreq):
        imports.settle_request(dreq.req)
        return native_release(dreq)

    def deferred(dreq, index):
        imports.settle_request(dreq.req)
        return native_deferred(dreq, index)

    def finished(q, *args, **kwargs):
        imports.settle_request(q)
        return native_finished(q, *args, **kwargs)

    queue._pollers, queue._release_request, queue._do_release = pollers, release, deferred
    coordinator.request_finished = finished
    worker.cpu_imports = imports
    import atexit
    atexit.register(imports.close)
    return imports
