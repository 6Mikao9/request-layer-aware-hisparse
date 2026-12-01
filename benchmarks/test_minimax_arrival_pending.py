from threading import Event, Thread

import pytest

from benchmarks.minimax_arrival_pending import PendingCopies, PendingKey, PendingNotReady


def _blocked(started, release):
    started.set()
    if not release.wait(3):
        raise RuntimeError("test did not release the CPU copy")
    return "copied"


def test_capacity_and_ready_owner_require_poll_then_single_claim():
    copies = PendingCopies(1)
    started, release = Event(), Event()
    a = PendingKey("a", 2, 0)
    other_slot = PendingKey("b", 3, 0)
    next_owner = PendingKey("c", 2, 1)
    try:
        assert copies.submit(a, lambda: _blocked(started, release))
        assert started.wait(3)
        assert not copies.poll(a)
        with pytest.raises(PendingNotReady):
            copies.claim(a)
        assert not copies.submit(other_slot, lambda: None)
        with pytest.raises(ValueError, match="outstanding owner"):
            copies.submit(next_owner, lambda: None)
        with pytest.raises(ValueError, match="outstanding owner"):
            copies.submit(a, lambda: None)
        release.set()
        assert copies._jobs[a].result(timeout=3) == "copied"
        with pytest.raises(PendingNotReady):
            copies.claim(a)
        assert copies.poll(a) and copies.poll(a)
        assert len(copies) == 1 and not copies.submit(other_slot, lambda: None)
        assert copies.claim(a) == "copied"
        assert a not in copies and len(copies) == 0
        with pytest.raises(KeyError):
            copies.claim(a)
        with pytest.raises(ValueError, match="already used"):
            copies.submit(a, lambda: None)
        assert copies.submit(next_owner, lambda: None)
    finally:
        release.set()
        copies.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        copies.submit(other_slot, lambda: None)
    copies.shutdown()


def test_executor_submit_failure_cannot_run_a_rejected_copy(monkeypatch):
    copies = PendingCopies()
    key = PendingKey("a", 0, 0)
    queued, written = [], []
    original = copies._executor.submit

    def enqueue_then_fail(task):
        queued.append(task)
        raise RuntimeError("executor failed to start")

    try:
        monkeypatch.setattr(copies._executor, "submit", enqueue_then_fail)
        with pytest.raises(RuntimeError, match="failed to start"):
            copies.submit(key, lambda: written.append("rejected"))
        assert key not in copies
        assert queued[0]() is None
        assert not written
        monkeypatch.setattr(copies._executor, "submit", original)
        assert copies.submit(key, lambda: "accepted")
        assert copies._jobs[key].result(timeout=3) == "accepted"
        assert copies.poll(key) and copies.claim(key) == "accepted"
    finally:
        copies.shutdown()


def test_settle_cancels_queued_work_without_releasing_running_owner():
    copies = PendingCopies()
    started, release = Event(), Event()
    active = PendingKey("a", 0, 0)
    queued = PendingKey("b", 1, 0)
    executed = []
    try:
        copies.submit(active, lambda: _blocked(started, release))
        assert started.wait(3)
        copies.submit(queued, lambda: executed.append("unexpected"))
        copies.settle(queued)
        assert queued not in copies and active in copies
        assert not executed
    finally:
        release.set()
        copies.shutdown()
    assert not executed


def test_settle_waits_for_running_write():
    copies = PendingCopies()
    started, release, settling, returned = Event(), Event(), Event(), Event()
    key = PendingKey("a", 0, 0)
    copies.submit(key, lambda: _blocked(started, release))
    assert started.wait(3)

    def abort():
        settling.set()
        copies.settle(key)
        returned.set()

    thread = Thread(target=abort)
    thread.start()
    try:
        assert settling.wait(3)
        assert not returned.wait(0.03)
    finally:
        release.set()
        thread.join(3)
        copies.shutdown()
    assert returned.is_set() and key not in copies


def test_job_failure_owns_slot_until_settled_and_shutdown_waits_for_other_writer():
    copies = PendingCopies()
    failed, running = PendingKey("a", 0, 0), PendingKey("b", 1, 0)
    started, release, settling = Event(), Event(), Event()
    errors = []

    def fail():
        raise ValueError("CPU copy failed")

    copies.submit(failed, fail)
    copies.submit(running, lambda: _blocked(started, release))
    assert started.wait(3)
    with pytest.raises(ValueError, match="CPU copy failed"):
        copies.poll(failed)
    assert failed in copies
    with pytest.raises(PendingNotReady):
        copies.claim(failed)
    with pytest.raises(ValueError, match="outstanding owner"):
        copies.submit(PendingKey("c", 0, 1), lambda: None)

    def shutdown():
        settling.set()
        try:
            copies.shutdown()
        except BaseExceptionGroup as error:
            errors.append(error)

    thread = Thread(target=shutdown)
    thread.start()
    try:
        assert settling.wait(3)
        thread.join(0.03)
        assert thread.is_alive() and not errors
    finally:
        release.set()
        thread.join(3)
    assert not thread.is_alive() and len(copies) == 0
    assert len(errors) == 1
    assert str(errors[0].exceptions[0]) == "CPU copy failed"


def test_settle_surfaces_failed_job_and_allows_next_generation():
    copies = PendingCopies()
    key = PendingKey("a", 0, 0)

    def fail():
        raise ValueError("stage failed")

    try:
        assert copies.submit(key, fail)
        with pytest.raises(ValueError, match="stage failed"):
            copies._jobs[key].result(timeout=3)
        for _ in range(2):
            with pytest.raises(ValueError, match="stage failed"):
                copies.poll(key)
        assert key in copies
        with pytest.raises(ValueError, match="stage failed"):
            copies.settle(key)
        assert key not in copies
        assert copies.submit(PendingKey("b", 0, 1), lambda: None)
    finally:
        copies.shutdown()
