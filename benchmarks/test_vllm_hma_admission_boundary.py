import pytest

from benchmarks.vllm_hma_admission_boundary import AdmissionBoundary

def test_terminal_diagnostic_reports_real_attempt_and_hides_request_ids():
    from enum import Enum
    from types import SimpleNamespace as NS

    from benchmarks.vllm_hma_admission_boundary import _attach_scheduler_hooks

    class Status(Enum):
        WAITING = 1

    private = "private-rid"
    request = NS(request_id=private, status=Status.WAITING,
                 _ssd_staged_input_sha256="private-hash", hisparse_host_import=False)
    imported = NS(request_id="private-earlier")
    hot = NS(hot_required={imported.request_id}, has_hot=lambda rid: False,
             get_num_required_blocks=lambda rid: 32)
    resident = NS(reclaimable_pages=lambda: {(imported.request_id, 3)},
                  release_resident_page=lambda *args: None,
                  adopt_resident_page=lambda *args: False)
    native = NS(has_host_cache=True, hot_managers=[hot], resident_managers=[resident],
                host_manager=NS(block_pool=NS(get_num_free_blocks=lambda: 600)),
                has_pending_work=lambda: False, has_pending_reclamation=lambda: False,
                request_states={}, get_num_host_blocks_to_allocate=lambda **kw: 67)
    planner = NS(get_num_blocks_to_allocate_by_pool=lambda **kw: (100 if kw["hisparse_host_import"] else 134,))
    manager = NS(hisparse_coordinator=native, coordinator=planner,
                 block_pools=[NS(get_num_free_blocks=lambda: 915)])

    def allocate(req, **kwargs):
        planner.get_num_blocks_to_allocate_by_pool(hisparse_host_import=False, apply_admission_cap=True)
        planner.get_num_blocks_to_allocate_by_pool(hisparse_host_import=True, apply_admission_cap=True)
        native.get_num_host_blocks_to_allocate(apply_admission_cap=True)
        return None

    def schedule():
        assert manager.allocate_slots(request, delay_cache_blocks=True, num_external_computed_tokens=8496,
                                      full_sequence_must_fit=True, reserved_blocks=(832,),
                                      reserved_host_blocks=2) is None
        return NS(num_scheduled_tokens={})

    manager.allocate_slots = allocate
    scheduler = NS(kv_cache_manager=manager, schedule=schedule, _inflight_prefills=[imported],
                   _try_promote_blocked_waiting_request=lambda request: False)
    events = []
    boundary = _attach_scheduler_hooks(
        scheduler, {"other": 128, "private-hash": 8496}, stalled_seconds=20, emit=events.append,
        debug_terminal_admission=True,
    )
    # No GPU I/O is implicated: one prior request is already verified but
    # most of the physical free pool is reserved before the terminal attempt.
    boundary.admit(imported.request_id, "other", "native-resident")
    boundary.publish(imported.request_id, lambda: None)
    scheduler.schedule()
    assert not any("terminal_admission" in row for row in events)
    with pytest.raises(ValueError, match="stalled on native admission"):
        scheduler.schedule()
    terminal = events[-1]["terminal_admission"]
    assert terminal["free_at_stop"] == {"device": [915], "host": 600}
    assert terminal["verified_inflight_prefills"] == terminal["verified_hot_required"] == 1
    assert terminal["verified_hot_fully_allocated"] == 0
    assert terminal["verified_unallocated_hot_blocks"] == 32
    assert terminal["verified_joint_reclaimable_pages"] == 1
    assert terminal["pending_native_reclamation"] is terminal["pending_native_work"] is False
    attempt = terminal["last_failed_attempt"]
    assert attempt["cohort_ordinal"] == 2
    assert attempt["reserved_blocks"] == (832,) and attempt["reserved_host_blocks"] == 2
    assert attempt["device_block_needs"] == [
        {"blocks": (134,), "full_sequence": True, "placement": "resident"},
        {"blocks": (100,), "full_sequence": True, "placement": "host_fallback"},
    ]
    assert attempt["host_block_needs"][0]["blocks"] == 67
    assert "private-" not in repr(events)



def test_publishes_partial_success_for_reclaim_but_holds_full_batch():
    boundary=AdmissionBoundary(["first-input","second-input"])
    boundary.admit("first","first-input","native-resident")
    pages={("first",1),("unrelated",2)}
    assert boundary.reclaimable_pages(pages)=={("unrelated",2)}
    with pytest.raises(ValueError,match="unverified"):
        boundary.record_released_page("first",1)

    published=[]
    boundary.publish("first",lambda:published.append("first"))
    assert published==["first"]
    assert boundary.reclaimable_pages(pages)==pages
    assert not boundary.can_decode(pending_native_work=False)
    boundary.record_released_page("first",1)

    boundary.admit("second","second-input","native-host")
    assert ("second",1) not in boundary.reclaimable_pages({("second",1)})
    boundary.publish("second",lambda:published.append("second"))
    assert not boundary.can_decode(pending_native_work=True)
    assert boundary.can_decode(pending_native_work=False)
    assert boundary.evidence()==dict(offered=2,admitted=2,verified=2,decode_barrier_released=True,
                                     initial_native_resident=1,initial_native_host=1,
                                     completed_eviction_pages=1,completed_eviction_pages_before_decode=1,
                                     requests_with_completed_eviction=1)


def test_failed_native_publication_protects_pages_and_rejects_duplicates():
    boundary=AdmissionBoundary(["p1","p2"])
    boundary.admit("r1","p1","native-resident")

    def fail():
        raise ValueError("native cache publication failed")

    with pytest.raises(ValueError,match="publication failed"):
        boundary.publish("r1",fail)
    assert not boundary.reclaimable_pages({("r1",0)})
    assert not boundary.can_decode(pending_native_work=False)
    with pytest.raises(ValueError,match="duplicate"):
        boundary.admit("different","p1","native-host")


def test_no_fit_requires_no_remaining_io_or_inflight_import():
    boundary=AdmissionBoundary(["p1","p2"])
    boundary.admit("r1","p1","native-resident")
    boundary.require_progress(admission_blocked=True,pending_native_work=False)
    boundary.publish("r1",lambda:None)
    boundary.require_progress(admission_blocked=True,pending_native_work=True)
    with pytest.raises(ValueError,match="stalled on native admission"):
        boundary.require_progress(admission_blocked=True,pending_native_work=False)


def test_staged_scheduler_moves_nine_after_partial_readback_and_a_native_spill():
    from enum import Enum
    from types import SimpleNamespace

    from benchmarks.vllm_hma_admission_boundary import _attach_scheduler_hooks, drain_worker_receipts

    class Status(Enum):
        WAITING = 1
        WAITING_FOR_REMOTE_KVS = 2
        RUNNING = 3

    class Resident:
        block_size=128

        def __init__(self):
            self.pages=set()

        def reclaimable_pages(self):
            return self.pages.copy()

        def release_resident_page(self,rid,page):
            key=rid,page
            if key in self.pages:
                self.pages.remove(key)
                return key

        def get_resident_page(self,rid,page):
            return (rid,page) if (rid,page) in self.pages else None

        def adopt_resident_page(self,rid,page,block):
            self.pages.add((rid,page))
            return True

    class Coordinator:
        has_host_cache=True

        def __init__(self):
            self.resident_managers=[Resident()]
            self.native_spills=[]
            self.request_states={}

        def has_pending_work(self):
            return bool(self.native_spills)

        def no_forward(self):
            if self.native_spills:
                rid,page=self.native_spills.pop()
                self.resident_managers[0].release_resident_page(rid,page)
                self.request_states[rid]=SimpleNamespace(valid_pages={page})

    class Manager:
        def __init__(self):
            self.hisparse_coordinator=Coordinator()

        def allocate_slots(self,request,**kwargs):
            coordinator=self.hisparse_coordinator
            resident=coordinator.resident_managers[0]
            if len(resident.pages)==8:
                candidates=resident.reclaimable_pages()
                if candidates and not coordinator.has_pending_work():
                    coordinator.native_spills.append(min(candidates))
                return None
            request.hisparse_host_import=request.request_id=="r8"
            if not request.hisparse_host_import:
                resident.pages.add((request.request_id,0))
            else:
                coordinator.request_states[request.request_id]=SimpleNamespace(valid_pages={0})
            return object()

    class Scheduler:
        def __init__(self):
            self.kv_cache_manager=Manager()
            self.queue=[SimpleNamespace(request_id=f"r{i}",status=Status.WAITING,num_preemptions=0,
                                        _ssd_staged_input_sha256=f"p{i}") for i in range(9)]
            self.requests={request.request_id:request for request in self.queue}
            self.finished_recving_kv_req_ids=set()
            self.failed_recving_kv_req_ids=set()
            self.published=[]

        def _try_promote_blocked_waiting_request(self,request):
            return request.status is Status.WAITING

        def _update_waiting_for_remote_kv(self,request):
            self.finished_recving_kv_req_ids.remove(request.request_id)
            self.published.append(request.request_id)

        def schedule(self):
            scheduled={}
            # Exercise the adverse order: new allocation before already
            # admitted requests' native readback publications in this scan.
            for request in reversed(self.queue):
                if request.status is Status.WAITING_FOR_REMOTE_KVS:
                    if self._try_promote_blocked_waiting_request(request):
                        scheduled[request.request_id]=1
                        request.status=Status.RUNNING
                elif request.status is Status.RUNNING:
                    scheduled[request.request_id]=1
                else:
                    allocated=self.kv_cache_manager.allocate_slots(
                        request,delay_cache_blocks=True,num_external_computed_tokens=128)
                    if allocated is not None:
                        request.status=Status.WAITING_FOR_REMOTE_KVS
            return SimpleNamespace(num_scheduled_tokens=scheduled)

    scheduler=Scheduler()
    # Use original workload order for first admission, then encounter B9 first.
    scheduler.queue.reverse()
    events=[]
    boundary=_attach_scheduler_hooks(scheduler,{f"p{i}":128 for i in range(9)},stalled_seconds=300,
                                     emit=events.append,decode_tokens=2)
    coordinator=scheduler.kv_cache_manager.hisparse_coordinator

    assert not scheduler.schedule().num_scheduled_tokens
    assert list(boundary.admitted)==[f"r{i}" for i in range(8)]
    assert not coordinator.has_pending_work()

    def worker_receipts(*rids):
        result=SimpleNamespace(finished_recving=set(),failed_recving=set())
        drain_worker_receipts(set(rids),set(),result)
        scheduler.finished_recving_kv_req_ids.update(result.finished_recving)

    scheduler.queue.reverse()
    worker_receipts(*(f"r{i}" for i in range(8)))
    assert not scheduler.schedule().num_scheduled_tokens
    assert len(scheduler.published)==8
    assert not coordinator.has_pending_work()
    assert not scheduler.schedule().num_scheduled_tokens
    assert coordinator.has_pending_work()
    coordinator.no_forward()
    assert not scheduler.schedule().num_scheduled_tokens
    assert boundary.admitted["r8"]==("p8","native-host")
    worker_receipts("r8")
    assert not scheduler.schedule().num_scheduled_tokens
    assert len(scheduler.published)==9
    assert scheduler.schedule().num_scheduled_tokens=={f"r{i}":1 for i in range(9)}
    assert len(scheduler.published)==len(set(scheduler.published))==9
    assert boundary.evidence()["completed_eviction_pages_before_decode"]==1
    snapshot=events[-1]
    assert snapshot["event"]=="prompt_placement" and snapshot["before_decode_ordinal"]==1
    assert snapshot["placement"]["host_only_manager_pages"]==2
    assert "r8" not in str(events) and "p8" not in str(events)
    assert scheduler.schedule().num_scheduled_tokens=={f"r{i}":1 for i in range(9)}
    terminal=events[-1]
    assert terminal["event"]=="trace_complete" and terminal["scheduled_decode_ordinals"]==2
    assert terminal["request_status_counts"]=={"RUNNING":9}
    assert not terminal["pending_native_work"]
    assert terminal["final_prompt_placement"]["host_only_manager_pages"]==2
    with pytest.raises(ValueError,match="promotion"):
        coordinator.resident_managers[0].adopt_resident_page("r8",0,object())
    with pytest.raises(ValueError,match="fixed decode schedule"):
        scheduler.schedule()


def test_worker_completion_reports_each_verified_rid_and_clears_failed_batch():
    from types import SimpleNamespace

    from benchmarks.vllm_hma_admission_boundary import drain_worker_receipts

    ready={"verified"}
    failed=set()
    result=drain_worker_receipts(ready,failed,SimpleNamespace(finished_recving=set(),failed_recving=set()))
    assert result.finished_recving=={"verified"}
    assert not ready
    ready.add("another")
    failed.add("failed")
    result=drain_worker_receipts(ready,failed,SimpleNamespace(finished_recving=set(),failed_recving=set()))
    assert result.failed_recving=={"failed"} and not result.finished_recving
    assert not ready and not failed


def test_actual_placement_requires_host_validity_for_evicted_history():
    from types import SimpleNamespace

    from benchmarks.vllm_hma_admission_boundary import snapshot_prompt_placement

    coordinator=SimpleNamespace(
        has_pending_work=lambda:False,
        resident_managers=[SimpleNamespace(block_size=128,get_resident_page=lambda rid,p:1 if p else None)],
        request_states={"r":SimpleNamespace(valid_pages={0})},
    )
    assert snapshot_prompt_placement(coordinator,{"r":129})==dict(
        requests=1,resident_manager_pages=1,host_only_manager_pages=1,requests_with_host_only_pages=1)
    coordinator.request_states["r"].valid_pages.clear()
    with pytest.raises(ValueError,match="completed host"):
        snapshot_prompt_placement(coordinator,{"r":129})


def test_prompt_tail_becomes_host_only_after_enough_dispatch_and_valid_spill():
    from types import SimpleNamespace as NS

    from benchmarks.vllm_hma_admission_boundary import snapshot_prompt_placement

    state=NS(valid_pages={1})
    coordinator=NS(has_pending_work=lambda:False,request_states={"private-rid":state},
                   resident_managers=[NS(block_size=128,get_resident_page=lambda rid,p: 1 if p==0 else None)])
    prompts={"private-rid":129}
    with pytest.raises(ValueError,match="incomplete-page-boundary.*page=1.*host_valid=True.*full_token_boundary=128"):
        snapshot_prompt_placement(coordinator,prompts)
    with pytest.raises(ValueError,match="incomplete-page-boundary"):
        snapshot_prompt_placement(coordinator,prompts,{"private-rid":126})
    assert snapshot_prompt_placement(coordinator,prompts,{"private-rid":127})==dict(
        requests=1,resident_manager_pages=1,host_only_manager_pages=1,requests_with_host_only_pages=1)
    state.valid_pages.clear()
    with pytest.raises(ValueError,match="host-not-valid.*host_valid=False.*full_token_boundary=256") as error:
        snapshot_prompt_placement(coordinator,prompts,{"private-rid":127})
    assert "private-rid" not in str(error.value)


def test_hook_times_out_when_inflight_readback_never_finishes():
    from types import SimpleNamespace

    from benchmarks.vllm_hma_admission_boundary import _attach_scheduler_hooks

    resident=SimpleNamespace(reclaimable_pages=lambda:set(),release_resident_page=lambda *args:None,
                             adopt_resident_page=lambda *args:False)
    coordinator=SimpleNamespace(resident_managers=[resident],has_host_cache=True,has_pending_work=lambda:False)
    manager=SimpleNamespace(hisparse_coordinator=coordinator,allocate_slots=lambda request,**kwargs:object())
    scheduler=SimpleNamespace(kv_cache_manager=manager,schedule=lambda:SimpleNamespace(num_scheduled_tokens={}),
                              _try_promote_blocked_waiting_request=lambda request:False)
    now=iter([0,0.5,1.5])
    boundary=_attach_scheduler_hooks(scheduler,["a"],stalled_seconds=1,clock=lambda:next(now))
    request=SimpleNamespace(request_id="r",_ssd_staged_input_sha256="a",hisparse_host_import=False)
    manager.allocate_slots(request,delay_cache_blocks=True,num_external_computed_tokens=128)
    scheduler.schedule()
    scheduler.schedule()
    with pytest.raises(TimeoutError,match="no admission"):
        scheduler.schedule()
    assert not boundary.released


@pytest.mark.parametrize("host_scheduled", [0, 2])
@pytest.mark.parametrize("debug", [False, True])
def test_first_dispatch_rejection_explains_partial_or_non_unit_wave(host_scheduled, debug):
    from types import SimpleNamespace as NS

    from benchmarks.vllm_hma_admission_boundary import _attach_scheduler_hooks

    resident = NS(block_size=128, get_resident_page=lambda rid, page: object(),
                  reclaimable_pages=lambda: set(), release_resident_page=lambda *args: None,
                  adopt_resident_page=lambda *args: False)
    coordinator = NS(resident_managers=[resident], has_host_cache=True,
                     has_pending_work=lambda: False, request_states={},
                     host_manager=NS(block_pool=NS(get_num_free_blocks=lambda: 40)),
                     get_num_host_blocks_to_allocate=lambda: 1)
    manager = NS(hisparse_coordinator=coordinator,
                 coordinator=NS(get_num_blocks_to_allocate_by_pool=lambda: (4,)),
                 block_pools=[NS(get_num_free_blocks=lambda: 3)])
    requests = {
        rid: NS(request_id=rid, status=NS(name="WAITING"), num_computed_tokens=128,
                num_tokens=129, num_preemptions=0,
                hisparse_host_import=(rid == "private-host"))
        for rid in ("private-main", "private-host")
    }

    def allocate(request, count):
        manager.coordinator.get_num_blocks_to_allocate_by_pool()
        coordinator.get_num_host_blocks_to_allocate()
        return object() if not request.hisparse_host_import or host_scheduled else None

    def native_schedule():
        scheduled = {}
        for request in requests.values():
            count = host_scheduled if request.hisparse_host_import and host_scheduled else 1
            if manager.allocate_slots(request,count) is None:
                break
            scheduled[request.request_id] = count
            request.status = NS(name="RUNNING")
            request.num_computed_tokens += count
        return NS(num_scheduled_tokens=scheduled)

    manager.allocate_slots = allocate
    scheduler = NS(kv_cache_manager=manager, requests=requests, schedule=native_schedule,
                   _try_promote_blocked_waiting_request=lambda request: True)
    events = []
    options = {"debug_first_dispatch":True} if debug else {}
    boundary = _attach_scheduler_hooks(scheduler,{"sha-a":128,"sha-b":128},
                                       stalled_seconds=1,emit=events.append,**options)
    for rid,key,path in (("private-main","sha-a","native-resident"),
                         ("private-host","sha-b","native-host")):
        boundary.admit(rid,key,path)
        boundary.publish(rid,lambda:None)

    with pytest.raises(ValueError,match="one full-wave decode step"):
        scheduler.schedule()
    receipt = events[-1]
    assert receipt["event"] == "decode_dispatch_rejected"
    assert receipt["target_scheduled_count"] == (2 if host_scheduled else 1)
    host = receipt["requests"][1]
    assert host["scheduled_tokens"] == host_scheduled
    if debug:
        assert receipt["device_and_host_free_before"] == {"device":[3],"host":40}
        assert host["before"]["tokens_remaining"] == 1
        assert host["allocate_attempts"][0]["allocated"] == bool(host_scheduled)
        assert host["allocate_attempts"][0]["device_block_needs"] == [(4,)]
        assert host["allocate_attempts"][0]["host_block_needs"] == [1]
    else:
        assert receipt["device_and_host_free_before"] is None
        assert "before" not in host and "allocate_attempts" not in host
    assert "private-host" not in str(receipt) and "sha-b" not in str(receipt)


@pytest.mark.parametrize("invalid", [None, {"unknown":1}, {"request-a":2}])
def test_native_dispatch_retains_partial_rounds_and_empty_spill(invalid):
    from types import SimpleNamespace as NS

    from benchmarks.vllm_hma_admission_boundary import _attach_scheduler_hooks

    resident=NS(block_size=128,get_resident_page=lambda rid,page:object(),
                reclaimable_pages=lambda:set(),release_resident_page=lambda *args:None,
                adopt_resident_page=lambda *args:False)
    coordinator=NS(resident_managers=[resident],has_host_cache=True,
                   has_pending_work=lambda:coordinator.pending,pending=False,request_states={})
    manager=NS(hisparse_coordinator=coordinator,allocate_slots=lambda *args,**kwargs:object())
    requests={rid:NS(status=NS(name="RUNNING")) for rid in ("request-a","request-b")}
    outcomes=iter([(invalid or {"request-a":1},True),({},True),
                   ({"request-b":1},False),({"request-a":1,"request-b":1},False)])

    def schedule():
        scheduled,coordinator.pending=next(outcomes)
        return NS(num_scheduled_tokens=scheduled)

    scheduler=NS(kv_cache_manager=manager,schedule=schedule,requests=requests,
                 _try_promote_blocked_waiting_request=lambda request:False)
    events=[]
    boundary=_attach_scheduler_hooks(scheduler,{"cohort-a":128,"cohort-b":128},
                                     stalled_seconds=1,emit=events.append,
                                     native_dispatch=True,decode_tokens=2)
    for rid,key in (("request-a","cohort-a"),("request-b","cohort-b")):
        boundary.admit(rid,key,"native-resident")
        boundary.publish(rid,lambda:None)
    if invalid:
        with pytest.raises(ValueError,match="foreign, unverified or non-unit"):
            scheduler.schedule()
        return
    for _ in range(4):
        scheduler.schedule()
    rows=[event for event in events if event["event"]=="native_decode_dispatch"]
    assert [row["progress"] for row in rows]==[[[1,1]],[],[[2,1]],[[1,2],[2,2]]]
    assert [row["pending_after"] for row in rows]==[True,True,False,False]
    assert events[-1]["scheduled_d_tokens"]==4
    assert events[-1]["scheduled_decode_ordinals"]==3 and events[-1]["dispatch_rounds"]==4
