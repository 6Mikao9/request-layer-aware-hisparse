from enum import IntEnum
import sys
from threading import Event, Thread, get_ident
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from benchmarks import minimax_arrival_async_cpu as adapter


class KVPoll(IntEnum):
    Failed = 0
    Transferring = 2
    Success = 4


def request(slot, *, fake=True):
    q = NS(rid=f"arrival-{slot}", origin_input_ids=[3, 7, 11, 17], fake=fake,
           kv=NS(req_pool_idx=slot, kv_allocated_len=4, kv_committed_len=4),
           output_ids=[], return_sampling_mask=False, return_logprob=False)
    receiver = NS(state=KVPoll.Success)
    receiver.poll = lambda: receiver.state
    return NS(req=q, receiver=receiver, is_rebootstrap=False, host_staged=False)


def fixture(monkeypatch, tmp_path, *, hisparse=True, enabled=True, fail_copy=False):
    import atexit

    scheduler_thread = get_ident()
    starts, finished, native = [], [], []
    started, release = Event(), Event()
    requests = [request(slot) for slot in range(6)]
    requests[-1].req.fake = False
    utils = ModuleType("sglang.srt.disaggregation.utils")
    utils.__file__ = str(tmp_path / "utils.py")
    utils._is_fake_transfer = lambda q: q.fake
    disaggregation = ModuleType("sglang.srt.disaggregation")
    disaggregation.utils = utils
    base = ModuleType("sglang.srt.disaggregation.base")
    base.KVPoll = KVPoll
    for name, module in {
        "sglang": ModuleType("sglang"), "sglang.srt": ModuleType("sglang.srt"),
        disaggregation.__name__: disaggregation, base.__name__: base,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(adapter, "read_pinned", lambda path, checksum: (
        path.name == "utils.py" and checksum == adapter.UTILS_SHA) or pytest.fail("wrong source pin"))
    monkeypatch.setattr(adapter, "entry", lambda rid: dict(length=4, qualification=False))
    monkeypatch.setattr(atexit, "register", lambda *_: None)

    def unexpected(*_args, **_kwargs):
        pytest.fail("CPU background writer used CUDA or distributed collectives")

    monkeypatch.setattr(torch.cuda, "Event", unexpected)
    monkeypatch.setattr(dist, "all_reduce", unexpected)
    monkeypatch.setattr(dist, "all_gather_object", unexpected)

    class Ticket:
        def __init__(self, rows):
            self.rows = rows.clone()

        def copy(self):
            assert get_ident() != scheduler_thread
            assert self.rows.device.type == "cpu"
            started.set()
            if not release.wait(3):
                raise RuntimeError("test did not release background writer")
            if fail_copy:
                raise ValueError("background CPU copy failed")
            finished.append(self)
            return self

    def prepare(e, rank, ids, main, rows, *, readback):
        assert get_ident() == scheduler_thread
        assert rows.numel() == len(ids) == e["length"] == 4
        assert rank == 0 and not readback
        ticket = Ticket(rows)
        starts.append(ticket)
        return ticket

    coordinator = NS(
        req_to_host_pool=torch.arange(24).view(6, 4), mem_pool_host=object(),
        is_m3_hisparse=True, skip_io=False, device_buffer_size=4096, page_size=128,
        request_finished=lambda q: native.append(("finished", q)),
    )
    worker = NS(cfg=dict(async_cpu_main=enabled, transport={d.req.rid: True for d in requests}),
                qualified=True, committed=set(), cache=NS(prepare_cpu_main=prepare),
                emit=lambda *_args, **_kwargs: None)
    scheduler = NS(enable_hisparse=hisparse, enable_decode_hicache=False,
                   hisparse_coordinator=coordinator, _minimax_arrival=worker)
    queue = NS(
        scheduler=scheduler, queue=requests, tp_rank=0, enable_staging=False, enable_host_receive=False,
        spec_algorithm=NS(is_none=lambda: True),
        _pollers=lambda: [d.receiver for d in requests],
        _release_request=lambda d: native.append(("release", d.req)),
        _do_release=lambda d, i: native.append(("deferred", d.req, i)),
    )
    return NS(queue=queue, worker=worker, requests=requests, coordinator=coordinator,
              started=started, release=release, native=native, starts=starts, finished=finished)


def test_tp_min_blocks_publication_and_repolls_one_owner_until_claim(monkeypatch, tmp_path):
    f = fixture(monkeypatch, tmp_path)
    imports = adapter.install(f.queue, f.worker)
    d = f.requests[0]
    gate = f.queue._pollers()[0]
    try:
        # Seven peers ready still leave local native publication below Success.
        for _ in range(3):
            assert min(gate.poll(), *([KVPoll.Success] * 7)) == KVPoll.Transferring
        assert f.started.wait(3)
        assert imports.started == len(f.starts) == 1
        assert d.req.output_ids == [] and not f.worker.committed
        f.release.set()
        job = imports.jobs[d.req.rid]
        assert imports.pending._jobs[job.key].result(timeout=3) is job.ticket
        # Local ready does not publish while any of the eight peers is slow.
        assert min(gate.poll(), *([KVPoll.Success] * 6), KVPoll.Transferring) == KVPoll.Transferring
        replacement = request(0)
        replacement.req.rid = "different-owner"
        with pytest.raises(ValueError, match="outstanding owner"):
            imports.prepare(replacement)
        assert min(gate.poll(), *([KVPoll.Success] * 7)) == KVPoll.Success
        assert imports.claim(d) is job.ticket
        assert imports.prepare(replacement).key.generation == job.key.generation + 1
    finally:
        f.release.set()
        imports.close()


@pytest.mark.parametrize("release_path", ["receiver_failed", "coordinator", "normal", "deferred"])
def test_every_failure_or_release_path_waits_for_existing_writer(monkeypatch, tmp_path, release_path):
    f = fixture(monkeypatch, tmp_path)
    imports = adapter.install(f.queue, f.worker)
    d = f.requests[0]
    gate = f.queue._pollers()[0]
    assert gate.poll() == KVPoll.Transferring
    assert f.started.wait(3)
    f.requests[0].receiver.state = KVPoll.Failed
    begin, returned = Event(), Event()
    errors = []
    actions = dict(receiver_failed=gate.poll, coordinator=lambda: f.coordinator.request_finished(d.req),
                   normal=lambda: f.queue._release_request(d), deferred=lambda: f.queue._do_release(d, 5))

    def abort():
        begin.set()
        try:
            actions[release_path]()
        except BaseException as error:
            errors.append(error)
        finally:
            returned.set()

    thread = Thread(target=abort)
    thread.start()
    try:
        assert begin.wait(3)
        assert not returned.wait(0.03)
        assert not f.native and not f.finished
    finally:
        f.release.set()
        thread.join(3)
        imports.close()
    assert returned.is_set() and not errors
    assert len(f.finished) == 1 and d.req.rid not in imports.jobs
    assert len(f.native) == (0 if release_path == "receiver_failed" else 1)


def test_publication_respects_capacity_and_leaves_nonfake_native(monkeypatch, tmp_path):
    f = fixture(monkeypatch, tmp_path)
    imports = adapter.install(f.queue, f.worker)
    try:
        gates = f.queue._pollers()
        for gate in gates[:4]:
            assert gate.poll() == KVPoll.Transferring
        assert gates[4].poll() == KVPoll.Transferring
        assert len(f.starts) == len(imports.pending) == 4
        assert gates[5] is f.requests[5].receiver and gates[5].poll() == KVPoll.Success
        assert f.requests[4].req.rid not in imports.jobs
    finally:
        f.release.set()
        imports.close()


def test_background_error_propagates_into_native_min_failure(monkeypatch, tmp_path):
    f = fixture(monkeypatch, tmp_path, fail_copy=True)
    imports = adapter.install(f.queue, f.worker)
    d = f.requests[0]
    gate = f.queue._pollers()[0]
    try:
        assert gate.poll() == KVPoll.Transferring
        f.release.set()
        job = imports.jobs[d.req.rid]
        with pytest.raises(ValueError, match="background CPU copy failed"):
            imports.pending._jobs[job.key].result(timeout=3)
        assert min(gate.poll(), *([KVPoll.Success] * 7)) == KVPoll.Failed
        assert gate.poll() == KVPoll.Failed and len(f.starts) == 1
        assert d.req.rid not in imports.jobs
        assert d.req.output_ids == [] and not f.worker.committed
    finally:
        f.release.set()
        imports.close()


@pytest.mark.parametrize(("hisparse", "enabled"), [(False, True), (True, False)])
def test_resident_and_disabled_leaves_native_methods_intact(monkeypatch, tmp_path, hisparse, enabled):
    f = fixture(monkeypatch, tmp_path, hisparse=hisparse, enabled=enabled)
    native = f.queue._pollers, f.queue._release_request, f.queue._do_release
    assert adapter.install(f.queue, f.worker) is None
    assert (f.queue._pollers, f.queue._release_request, f.queue._do_release) == native
    assert all(gate is d.receiver for gate, d in zip(f.queue._pollers(), f.requests))
