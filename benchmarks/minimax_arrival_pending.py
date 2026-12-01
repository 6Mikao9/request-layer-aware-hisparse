"""Bounded CPU-only copy ownership, managed by one scheduler thread."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Event


@dataclass(frozen=True)
class PendingKey:
    rid: str
    slot: int
    generation: int

    def __post_init__(self):
        if (type(self.rid) is not str or not self.rid
                or type(self.slot) is not int or self.slot < 0
                or type(self.generation) is not int or self.generation < 0):
            raise ValueError("invalid CPU copy ownership key")


class PendingNotReady(RuntimeError):
    """A CPU copy is still outstanding."""


class PendingCopies:
    """Copy into caller-owned destinations without letting jobs outlive their slot.

    Only the scheduler thread may call this manager. The closures run on the
    single executor thread and must not invoke this manager, use CUDA/TP, or
    release their destinations. Each slot's generation increases on reuse.
    """

    def __init__(self, max_outstanding=4):
        if type(max_outstanding) is not int or max_outstanding <= 0:
            raise ValueError("pending copy capacity must be a positive integer")
        self._capacity = max_outstanding
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arrival-cpu-copy")
        self._jobs = {}
        self._slots = {}
        self._ready = set()
        self._latest_generation = {}
        self._closed = False

    def __contains__(self, key):
        return key in self._jobs

    def __len__(self):
        return len(self._jobs)

    def submit(self, key, copy):
        """Reserve a slot only after executor submission succeeds."""
        if self._closed:
            raise RuntimeError("pending CPU copy executor is closed")
        if not isinstance(key, PendingKey) or not callable(copy):
            raise ValueError("CPU copy needs an ownership key and a callable")
        if key.slot in self._slots:
            raise ValueError("CPU copy slot already has an outstanding owner")
        if key.generation <= self._latest_generation.get(key.slot, -1):
            raise ValueError("CPU copy slot generation was already used")
        if len(self._jobs) == self._capacity:
            return False
        admitted = Event()
        accepted = False

        def run_copy():
            admitted.wait()
            if accepted:
                return copy()

        try:
            job = self._executor.submit(run_copy)
            self._jobs[key] = job
            self._slots[key.slot] = key
            self._latest_generation[key.slot] = key.generation
            accepted = True
        except BaseException:
            self._jobs.pop(key, None)
            self._slots.pop(key.slot, None)
            raise
        finally:
            # An executor can fail to start after already enqueueing work.
            # The rejected callable must never reach the destination rows.
            admitted.set()
        return True

    def poll(self, key):
        """Check readiness without waiting, leaving failures owned until settled."""
        job = self._jobs[key]
        if not job.done():
            return False
        job.result()
        self._ready.add(key)
        return True

    def _retire(self, key):
        del self._jobs[key]
        del self._slots[key.slot]
        self._ready.discard(key)

    def claim(self, key):
        """Return a successful result once, after the worker has finished writing."""
        job = self._jobs[key]
        if key not in self._ready:
            raise PendingNotReady("CPU copy has not passed a readiness poll")
        result = job.result()
        self._retire(key)
        return result

    def _wait_and_retire(self, key, job):
        try:
            if not job.cancelled():
                job.result()
        finally:
            # If the scheduler itself is interrupted while waiting, ownership
            # must remain with a still-running copy.
            if job.done():
                self._retire(key)

    def settle(self, key):
        """Cancel a queued copy or wait for a running copy before releasing ownership."""
        job = self._jobs[key]
        job.cancel()
        self._wait_and_retire(key, job)

    def settle_all(self):
        """Cancel queued work and wait for every active writer, even after failure."""
        pending = tuple(self._jobs.items())
        for _, job in pending:
            job.cancel()
        errors = []
        for key, job in pending:
            try:
                self._wait_and_retire(key, job)
            except BaseException as error:
                errors.append(error)
        if errors:
            raise BaseExceptionGroup("pending CPU copy failures", errors)

    def shutdown(self):
        """Settle ownership and close the worker; repeated shutdown is harmless."""
        if self._closed:
            return
        self._closed = True
        try:
            self.settle_all()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
