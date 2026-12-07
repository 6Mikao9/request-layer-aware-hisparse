"""Scheduler-side state for separating verified SSD intake from full-wave decode."""

from collections import Counter
from functools import wraps
from hashlib import sha256
from pathlib import Path
from time import monotonic, monotonic_ns
import os


SOURCE_PINS = {
    "core/sched/scheduler.py": "22269886a69a1d2265d624f1c7907a646398efb546b942d9032172d0ec9700a6",
    "core/kv_cache_manager.py": "58296c2e58569438f0e021d371826fc367aa893d1a2e852ad185aa859f7c6e48",
    "core/single_type_kv_cache_manager.py": "687320e8a2309bdca8c3ba500bae1a4f78d4a70f9786380aca6fac901ac111f0",
    "core/hisparse_coordinator.py": "f47e9c869f4092867522df3d48a1d00ef5300e79a8a2ff11141625e295f7f94f",
}
PLACEMENT_SNAPSHOT_ENV = "VLLM_HMA_PROMPT_PLACEMENT_SNAPSHOT_MODE"
COHORT_READY_ENV = "VLLM_HMA_RECORD_COHORT_READY"


class AdmissionBoundary:
    """Keep fresh imported pages out of reclaim until native publication succeeds.

    The connector owns byte validation and TP voting. Call publish only after
    successful native finished_recving, with its scheduler bookkeeping as the
    callback. This object does not allocate blocks or select an eviction policy.
    """

    def __init__(self, offered, *, dynamic_restore=False):
        offered=tuple(offered)
        self.expected=frozenset(offered)
        if not offered or len(offered)!=len(self.expected):
            raise ValueError("expected a distinct sealed SSD cohort")
        self.admitted={}
        self.verified=set()
        self.reclaimed=set()
        self.dynamic_restore=dynamic_restore
        self.placement_version=0
        self.manager_evictions=0
        self.manager_restores=0
        self.released=False
        self.reclaimed_before_release=None

    def admit(self, rid, key, placement):
        if (self.released or key not in self.expected or rid in self.admitted
                or any(old_key==key for old_key,_ in self.admitted.values())
                or placement not in ("native-host","native-resident")):
            raise ValueError("unexpected or duplicate native SSD admission")
        self.admitted[rid]=(key,placement)

    def publish(self, rid, native_publish):
        if rid not in self.admitted or rid in self.verified:
            raise ValueError("unexpected or duplicate finished SSD import")
        native_publish()
        self.verified.add(rid)

    def reclaimable_pages(self, native_pages):
        protected=self.protected_request_ids()
        return {(rid,page) for rid,page in native_pages if rid not in protected}

    def protected_request_ids(self):
        return self.admitted.keys()-self.verified

    def record_released_page(self, rid, page):
        """Record a completed native resident eviction, rather than a queued copy."""
        if rid not in self.verified:
            raise ValueError("native reclaim released an unverified SSD page")
        self.reclaimed.add((rid,page))
        self.manager_evictions+=1
        self.placement_version+=1

    def record_restored_page(self, rid):
        if not self.dynamic_restore or rid not in self.verified:
            raise ValueError("staged restore requires a verified dynamic import")
        self.manager_restores+=1
        self.placement_version+=1

    def can_decode(self, *, pending_native_work):
        if self.released:
            return True
        if len(self.verified)==len(self.expected) and not pending_native_work:
            self.released=True
            self.reclaimed_before_release=len(self.reclaimed)
        return self.released

    def require_progress(self, *, admission_blocked, pending_native_work):
        """Detect a blocked whole-wave barrier when no transfer can advance it."""
        if (admission_blocked and not pending_native_work and len(self.admitted)<len(self.expected)
                and self.admitted.keys()==self.verified):
            raise ValueError("staged SSD wave stalled on native admission with no pending transfer")

    def evidence(self):
        paths=Counter(placement for _,placement in self.admitted.values())
        evidence = dict(offered=len(self.expected), admitted=len(self.admitted),
                    verified=len(self.verified), decode_barrier_released=self.released,
                    initial_native_resident=paths["native-resident"], initial_native_host=paths["native-host"],
                    completed_eviction_pages=len(self.reclaimed),
                    completed_eviction_pages_before_decode=self.reclaimed_before_release,
                    requests_with_completed_eviction=len({rid for rid,_ in self.reclaimed}))
        if self.dynamic_restore:
            evidence.update(placement_version=self.placement_version,
                            completed_manager_evictions=self.manager_evictions,
                            completed_manager_restores=self.manager_restores)
        return evidence


def pin_scheduler_sources(v1_root):
    """Check on-disk native sources before installing an in-process benchmark hook."""
    for relative,expected in SOURCE_PINS.items():
        path=Path(v1_root)/relative
        if sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"unexpected native SSD boundary source {relative}")


def drain_worker_receipts(ready, failed, result):
    """Per-RID variant of the worker completion API, after the existing TP vote."""
    if failed:
        result.failed_recving.update(failed)
        ready.clear()
        failed.clear()
    else:
        result.finished_recving.update(ready)
        ready.clear()
    return result


def snapshot_prompt_placement(coordinator, verified_prompt_tokens, decode_dispatched=None):
    """Count verified prompt pages, including tails filled during decode.

    Dispatched decode tokens bound how far a request could have grown. Only
    native valid_pages proves that a host page finished publication.
    """
    managers=coordinator.resident_managers
    sizes={manager.block_size for manager in managers}
    if not verified_prompt_tokens or len(sizes)!=1 or coordinator.has_pending_work():
        raise ValueError("cannot inspect unsettled imported placement")
    size=sizes.pop()
    resident=host_only=mixed_requests=0
    for rid,length in verified_prompt_tokens.items():
        if type(length) is not int or length<=0:
            raise ValueError("invalid verified prompt length")
        state=coordinator.request_states.get(rid)
        dispatched=decode_dispatched.get(rid,0) if decode_dispatched is not None else 0
        full_boundary=(length+dispatched)//size*size
        host=0
        for page in range((length+size-1)//size):
            present=sum(manager.get_resident_page(rid,page) is not None for manager in managers)
            missing=len(managers)-present
            if missing:
                host_valid=state is not None and page in state.valid_pages
                page_end=(page+1)*size
                if page_end>full_boundary or not host_valid:
                    reason="incomplete-page-boundary" if page_end>full_boundary else "host-not-valid"
                    raise ValueError("nonresident imported page lacks completed host evidence "
                                     f"({reason}, page={page}, prompt_tail={page>=length//size}, "
                                     f"host_valid={host_valid}, page_end={page_end}, "
                                     f"full_token_boundary={full_boundary}, decode_dispatched={dispatched})")
            resident+=present
            host+=missing
        host_only+=host
        mixed_requests+=int(host>0)
    return dict(requests=len(verified_prompt_tokens),resident_manager_pages=resident,
                host_only_manager_pages=host_only,requests_with_host_only_pages=mixed_requests)


def candidate_scan_binding(manager):
    """Return the native method and live protection only for our installed wrapper."""
    binding = getattr(manager, "_ssd_candidate_scan_binding", None)
    if binding is not None and manager.reclaimable_pages is binding[0]:
        return binding[1], binding[2]
    return None


def _mapped_host_block(coordinator, rid, page):
    locate = getattr(coordinator, "_host_page", None)
    if callable(locate):
        match = locate(rid, page)
        return match[0] if match is not None else None
    index = page // coordinator.pages_per_host_block
    blocks = coordinator.host_manager.req_to_blocks.get(rid, ())
    return blocks[index] if index < len(blocks) and not blocks[index].is_null else None


def _completed_native_spill(coordinator, state, rid, page, host_block,
                            manager_index, current, expected):
    # Native release happens inside _apply_enqueued_spill, after the worker
    # quorum but before _complete_host_writes publishes the page as valid.
    transfer_id = state.pending_pages.get(page)
    if transfer_id is None or current is not expected:
        return False
    spill = coordinator.pending_spills.get(transfer_id)
    return (spill is not None and spill.transfer_id == transfer_id
            and spill.page == (rid, page) and spill.request_state is state
            and spill.host_block is host_block and spill.release_after
            and not spill.resident_released
            and spill.expected_worker_completions > 0
            and spill.worker_completions >= spill.expected_worker_completions
            and len(spill.resident_blocks) == len(coordinator.resident_managers)
            and spill.resident_blocks[manager_index] is current)


def install_scheduler_hooks(scheduler, offered, v1_root, *, stalled_seconds=300, emit=None,
                            debug_terminal_admission=False, plain_resident=False, persistent=False):
    pin_scheduler_sources(v1_root)
    snapshot_mode = os.environ.get(PLACEMENT_SNAPSHOT_ENV, "every_version")
    if snapshot_mode != "every_version" and os.environ.get("VLLM_HMA_WAVE_MODE") != "clean":
        raise ValueError("ingress-only prompt placement snapshots require clean mode")
    return _attach_scheduler_hooks(
        scheduler,offered,stalled_seconds=stalled_seconds,emit=emit,
        debug_first_dispatch=os.environ.get("VLLM_HMA_ADMISSION_DEBUG")=="1",
        debug_terminal_admission=debug_terminal_admission, plain_resident=plain_resident,
        native_dispatch=os.environ.get("VLLM_HMA_NATIVE_DISPATCH")=="1", persistent=persistent,
        placement_snapshot_mode=snapshot_mode,
        record_cohort_ready=os.environ.get(COHORT_READY_ENV)=="1",
    )


def _free_blocks(manager):
    host = getattr(manager.hisparse_coordinator, "host_manager", None)
    return dict(
        device=[pool.get_num_free_blocks() for pool in getattr(manager, "block_pools", ())],
        host=host.block_pool.get_num_free_blocks() if host is not None else None,
    )


def _terminal_resources(scheduler, boundary):
    """Aggregate allocator metadata without exposing request IDs or input data."""
    manager=scheduler.kv_cache_manager
    coordinator=manager.hisparse_coordinator
    hot=getattr(coordinator,"hot_managers",None)
    resident=getattr(coordinator,"resident_managers",None)
    missing=[]
    inflight=getattr(scheduler,"_inflight_prefills",None)
    verified_inflight=None
    if inflight is not None:
        verified_inflight=sum(request.request_id in boundary.verified for request in inflight)
    else:
        missing.append("inflight prefill set unavailable")
    hot_required=hot_allocated=unallocated_hot_blocks=None
    if hot is not None:
        hot_required=sum(any(rid in group.hot_required for group in hot) for rid in boundary.verified)
        hot_allocated=sum(bool(hot) and all(group.has_hot(rid) for group in hot) for rid in boundary.verified)
        unallocated_hot_blocks=sum(group.get_num_required_blocks(rid) for group in hot
                                   for rid in boundary.verified if rid in group.hot_required)
    else:
        missing.append("hot manager metadata unavailable")
    reclaimable=None
    if resident:
        pages=set.intersection(*(group.reclaimable_pages() for group in resident))
        reclaimable=sum(rid in boundary.verified for rid,_ in pages)
    else:
        missing.append("resident manager metadata unavailable")
    has_reclamation=getattr(coordinator,"has_pending_reclamation",None)
    if has_reclamation is None:
        missing.append("pending reclamation method unavailable")
    states=getattr(coordinator,"request_states",None)
    if states is None:
        missing.append("request transition state unavailable")
    return dict(free_at_stop=_free_blocks(manager),inflight_prefills=len(inflight) if inflight is not None else None,
                verified_inflight_prefills=verified_inflight,verified_hot_required=hot_required,
                verified_hot_fully_allocated=hot_allocated,verified_unallocated_hot_blocks=unallocated_hot_blocks,
                verified_joint_reclaimable_pages=reclaimable,pending_native_work=coordinator.has_pending_work(),
                pending_native_reclamation=has_reclamation() if has_reclamation is not None else None,
                verified_transition_targets=(sum(getattr(states.get(rid),"transition_target_pages",None) is not None
                                                 for rid in boundary.verified) if states is not None else None),
                unavailable=missing)


def _request_progress(request):
    computed = getattr(request, "num_computed_tokens", None)
    total = getattr(request, "num_tokens", None)
    return dict(
        status=getattr(getattr(request, "status", None), "name", "absent"),
        computed_tokens=computed,
        tokens_remaining=total-computed if total is not None and computed is not None else None,
        in_flight_tokens=getattr(request, "num_in_flight_tokens", None),
        preemptions=getattr(request, "num_preemptions", None),
        host_import=getattr(request, "hisparse_host_import", None),
        host_import_pending=getattr(request, "hisparse_host_import_pending", None),
    )


def _attach_scheduler_hooks(scheduler, offered, *, stalled_seconds, clock=monotonic, emit=None,
                            decode_tokens=512, debug_first_dispatch=False, native_dispatch=False,
                            debug_terminal_admission=False, plain_resident=False, persistent=False,
                            placement_snapshot_mode="every_version", record_cohort_ready=False):
    if (hasattr(scheduler,"_ssd_admission_boundary") or not 0<stalled_seconds<float("inf")
            or type(decode_tokens) is not int or decode_tokens<1):
        raise ValueError("invalid or duplicate staged SSD scheduler hook")
    if type(record_cohort_ready) is not bool or record_cohort_ready and (not native_dispatch or emit is None):
        raise ValueError("cohort-ready timestamp requires an observed native dispatch wave")
    manager=scheduler.kv_cache_manager
    coordinator=manager.hisparse_coordinator
    has_resident=bool(coordinator.resident_managers)
    if (has_resident, bool(coordinator.has_host_cache)) != ((False, False) if plain_resident else (True, True)):
        raise ValueError("staged SSD admission requires the declared native cache allocator")
    dynamic_restore = getattr(coordinator, "supports_staged_restore", False) is True
    authorize_restore = getattr(coordinator, "is_verified_restore_adoption", None)
    prepare_decode = getattr(coordinator, "prepare_sealed_wave_decode", None)
    from benchmarks.vllm_verified_resident_backing import DECODE_BOUNDARY_ENV, ENV, publisher
    verified_resident_backing = None if persistent else publisher(
        scheduler, offered, native_dispatch=native_dispatch, persistent=False, plain_resident=plain_resident)
    persistent_backing = persistent and (
        os.environ.get(ENV) == "1" or os.environ.get(DECODE_BOUNDARY_ENV) == "1")
    if dynamic_restore and not callable(authorize_restore):
        raise ValueError("dynamic staged restore requires a coordinator authorization hook")
    ingress_only = placement_snapshot_mode == "ingress_only"
    if placement_snapshot_mode not in ("every_version", "ingress_only") or (
        ingress_only and (not persistent or not native_dispatch or plain_resident or emit is None
                          or not (callable(getattr(coordinator, "_host_page", None))
                                  or (getattr(coordinator, "host_manager", None) is not None
                                      and getattr(coordinator, "pages_per_host_block", 0) > 0)))
    ):
        raise ValueError("ingress-only prompt placement requires an observed persistent HiSparse native wave")
    snapshot_evidence = {"snapshot_mode": "ingress_only"} if ingress_only else {}
    boundary=AdmissionBoundary(offered, dynamic_restore=dynamic_restore)
    native_allocate,native_promote,native_schedule=(
        manager.allocate_slots,scheduler._try_promote_blocked_waiting_request,scheduler.schedule)
    admission_blocked=False
    last_progress=None
    previous_progress=None
    last_placement_version=None
    last_placement=None
    lengths=offered if isinstance(offered,dict) else {}
    decode_steps=0
    dispatch_rounds=0
    dispatched=Counter()
    cohort_ordinals={key:i for i,key in enumerate(offered,1)}
    trace_complete=False
    first_dispatch=None
    attempt=None
    last_failed_admission=None

    @wraps(native_allocate)
    def allocate(request,*args,**kwargs):
        nonlocal admission_blocked,attempt,last_failed_admission
        key=getattr(request,"_ssd_staged_input_sha256",None)
        staged_import=key is not None and kwargs.get("delay_cache_blocks") and kwargs.get("num_external_computed_tokens",0)>0
        if boundary.released and kwargs.get("num_external_computed_tokens",0)>0:
            imports_ready=getattr(coordinator,"set_sealed_wave_imports_ready",None)
            if imports_ready is not None:
                imports_ready(False)
        inspect_terminal=debug_terminal_admission and emit is not None and not boundary.released and staged_import
        if first_dispatch is not None and request.request_id in first_dispatch:
            attempt=dict(requested_tokens=args[0] if args else kwargs.get("num_new_tokens"),
                         lookahead_tokens=kwargs.get("num_lookahead_tokens",0),
                         reserved_blocks=kwargs.get("reserved_blocks",0),
                         reserved_host_blocks=kwargs.get("reserved_host_blocks",0),
                         free_before=_free_blocks(manager),device_block_needs=[],host_block_needs=[])
            first_dispatch[request.request_id]["allocate_attempts"].append(attempt)
        elif inspect_terminal:
            attempt=dict(cohort_ordinal=cohort_ordinals.get(key),free_before=_free_blocks(manager),
                         reserved_blocks=kwargs.get("reserved_blocks",0),
                         reserved_host_blocks=kwargs.get("reserved_host_blocks",0),
                         full_sequence_must_fit=kwargs.get("full_sequence_must_fit",False),
                         device_block_needs=[],host_block_needs=[])
        try:
            result=native_allocate(request,*args,**kwargs)
            if attempt is not None:
                attempt.update(allocated=result is not None,free_after=_free_blocks(manager))
            if inspect_terminal:
                last_failed_admission=attempt if result is None else None
        finally:
            attempt=None
        if staged_import:
            if result is None:
                admission_blocked=True
            else:
                path="native-host" if request.hisparse_host_import else "native-resident"
                boundary.admit(request.request_id,key,path)
        return result

    def measure_needs(owner, name, field):
        native=getattr(owner,name,None)
        if native is None:
            return lambda: None
        had_override=name in vars(owner)

        @wraps(native)
        def measured(*args,**kwargs):
            result=native(*args,**kwargs)
            if attempt is not None:
                if debug_terminal_admission and not boundary.released:
                    attempt[field].append(dict(blocks=result,full_sequence=kwargs.get("apply_admission_cap",False),
                                               placement=("host_fallback" if kwargs.get("hisparse_host_import")
                                                          else "resident") if field=="device_block_needs" else None))
                else:
                    attempt[field].append(result)
            return result

        setattr(owner,name,measured)
        def restore():
            if had_override:
                setattr(owner,name,native)
            else:
                delattr(owner,name)
        return restore

    @wraps(native_promote)
    def promote(request):
        rid=request.request_id
        if rid not in boundary.admitted or getattr(request.status,"name",None)!="WAITING_FOR_REMOTE_KVS":
            return native_promote(request)
        if rid in scheduler.failed_recving_kv_req_ids:
            raise ValueError("staged SSD import failed native readback")
        if rid in scheduler.finished_recving_kv_req_ids:
            def publish_import():
                if verified_resident_backing is None:
                    if persistent_backing:
                        raise ValueError("verified resident backing point is not armed")
                    scheduler._update_waiting_for_remote_kv(request)
                    return
                verify, publish, _ = verified_resident_backing
                witness = verify(request, *boundary.admitted[rid])
                scheduler._update_waiting_for_remote_kv(request)
                publish(request, witness)

            boundary.publish(rid, publish_import)
        if not boundary.released:
            return False
        # Publication consumed the native completion token. Restore the
        # equivalent successful state transition without publishing twice.
        if request.num_preemptions:
            raise ValueError("staged SSD measurement request was preempted before decode")
        request.status=type(request.status).WAITING
        return True

    @wraps(native_schedule)
    def schedule(*args,**kwargs):
        nonlocal admission_blocked,last_progress,previous_progress,last_placement_version,last_placement,decode_steps,first_dispatch
        nonlocal dispatch_rounds,trace_complete
        admission_blocked=False
        # Open only at an iteration boundary. A final publication encountered
        # mid-scan must not let the last request decode ahead of earlier ones.
        pending=coordinator.has_pending_work()
        was_released=boundary.released
        cohort_verified = not was_released and not pending and len(boundary.verified) == len(boundary.expected)
        if cohort_verified and verified_resident_backing is not None:
            verified_resident_backing[2](boundary.verified)
        waiting_for_drain = (cohort_verified and prepare_decode is not None
                             and not prepare_decode())
        boundary.can_decode(pending_native_work=pending or waiting_for_drain)
        if boundary.released and not was_released:
            ready_ns = monotonic_ns() if persistent or record_cohort_ready else None
            if persistent:
                scheduler._ssd_all_ready_ns=ready_ns
            if record_cohort_ready:
                emit(dict(event="cohort_ready", ready_ns=ready_ns, clock="monotonic_ns",
                          pending_native_work=pending, **boundary.evidence()))
            imports_ready=getattr(coordinator,"set_sealed_wave_imports_ready",None)
            if imports_ready is not None:
                imports_ready(True)
        placement_version=boundary.placement_version
        if (not plain_resident and emit is not None and (not trace_complete if native_dispatch else decode_steps<decode_tokens)
                and boundary.released and not pending
                and placement_version!=last_placement_version
                and (not ingress_only or last_placement_version is None)
                and boundary.verified<=scheduler.requests.keys()):
            prompt_tokens={rid:lengths[key] for rid,(key,_) in boundary.admitted.items()}
            layout_dispatch=dispatched if native_dispatch else dict.fromkeys(prompt_tokens,decode_steps)
            last_placement=snapshot_prompt_placement(coordinator,prompt_tokens,layout_dispatch)
            emit(dict(event="prompt_placement",before_decode_ordinal=decode_steps+1,
                      placement=last_placement,**boundary.evidence(),
                      **snapshot_evidence,
                      **({"before_dispatch_round":dispatch_rounds+1} if native_dispatch else {})))
            last_placement_version=placement_version
        policy=getattr(coordinator,"policy",None) if persistent else None
        proposed_before=policy._last_proposed_epoch if policy is not None else 0
        pending_before=pending
        free_before=None
        restore_needs=[]
        first_debug=debug_first_dispatch and emit is not None and boundary.released and decode_steps==0
        terminal_debug=debug_terminal_admission and emit is not None and not boundary.released
        if first_debug:
            free_before=_free_blocks(manager)
            first_dispatch={
                rid:dict(before=_request_progress(scheduler.requests.get(rid)),allocate_attempts=[])
                for rid in boundary.admitted
            }
        if first_debug or terminal_debug:
            restore_needs.append(measure_needs(getattr(manager,"coordinator",None),
                                               "get_num_blocks_to_allocate_by_pool","device_block_needs"))
            restore_needs.append(measure_needs(coordinator,
                                               "get_num_host_blocks_to_allocate","host_block_needs"))
        started_ns=monotonic_ns() if native_dispatch and boundary.released and not trace_complete else None
        try:
            result=native_schedule(*args,**kwargs)
        finally:
            dispatch,first_dispatch=first_dispatch,None
            for restore in restore_needs:
                restore()
        if boundary.admitted or admission_blocked:
            pending=coordinator.has_pending_work()
            progress=(len(boundary.admitted),len(boundary.verified),boundary.placement_version)
            now=clock()
            if progress!=previous_progress:
                previous_progress,last_progress=progress,now
                if emit is not None and decode_steps<decode_tokens and (not ingress_only or not boundary.released):
                    emit(dict(event="admission_progress",**boundary.evidence()))
            else:
                try:
                    boundary.require_progress(admission_blocked=admission_blocked,pending_native_work=pending)
                    if not boundary.released and now-last_progress>=stalled_seconds:
                        raise TimeoutError("staged SSD wave made no admission, publication or reclaim progress")
                except (ValueError,TimeoutError) as error:
                    if emit is not None:
                        row=dict(event="admission_stalled",reason=str(error),**boundary.evidence())
                        if terminal_debug:
                            try:
                                terminal=_terminal_resources(scheduler,boundary)
                            except (AttributeError,TypeError,ValueError) as diagnostic_error:
                                terminal=dict(unavailable=[f"terminal metadata: {type(diagnostic_error).__name__}"])
                            terminal["last_failed_attempt"]=last_failed_admission
                            row["terminal_admission"]=terminal
                        emit(row)
                    raise
        scheduled=result.num_scheduled_tokens
        target={rid:count for rid,count in scheduled.items() if rid in boundary.admitted}
        if native_dispatch:
            if target and not boundary.released:
                raise ValueError("staged native decode started before import verification")
            if boundary.released and not trace_complete:
                if (set(scheduled)-boundary.verified
                        or any(type(count) is not int or count!=1 for count in scheduled.values())):
                    raise ValueError("native dispatch contains foreign, unverified or non-unit decode")
                dispatch_rounds+=1
                dispatched.update(target)
                if any(dispatched[rid]>decode_tokens for rid in target):
                    raise ValueError("native dispatch exceeds fixed per-request decode schedule")
                if target:
                    decode_steps+=1
                if emit is not None:
                    emit(dict(event="native_decode_dispatch",round=dispatch_rounds,
                              start_ns=started_ns,end_ns=monotonic_ns(),
                              pending_before=pending_before,pending_after=pending,
                              **({"route_epoch":getattr(getattr(coordinator,"policy",None),"epoch",0),
                                  "offload_layers":sorted(coordinator.route_layers) if policy is not None else (
                                      [] if plain_resident else list(range(60))),
                                  "proposed_before":proposed_before,
                                  "proposed_after":policy._last_proposed_epoch if policy is not None else 0,
                                  "route_pending":bool(getattr(getattr(coordinator,"policy",None),"pending",None))}
                                 if persistent else {}),
                              progress=sorted(
                                  [cohort_ordinals[boundary.admitted[rid][0]],dispatched[rid]]
                                  for rid in target)))
                if len(dispatched)==len(boundary.expected) and all(n==decode_tokens for n in dispatched.values()):
                    trace_complete=True
                    if emit is not None:
                        reclaim_stats=getattr(coordinator,"inflight_native_reclaim_stats",None)
                        emit(dict(event="trace_complete",dispatch_schema="native-variable-b-v1",
                                  scheduled_decode_ordinals=decode_steps,dispatch_rounds=dispatch_rounds,
                                  scheduled_d_tokens=sum(dispatched.values()),per_request_d_tokens=decode_tokens,
                                  pending_native_work=pending,
                                  final_prompt_placement=(last_placement if not ingress_only and not pending
                                                           and boundary.verified<=scheduler.requests.keys()
                                                           and boundary.placement_version==last_placement_version
                                                            else None),
                                  **(dict(snapshot_evidence, final_prompt_placement_observed=False)
                                     if ingress_only else {}),
                                  **({"inflight_native_reclaim_lifetime":dict(reclaim_stats)}
                                     if reclaim_stats is not None else {}),
                                  **boundary.evidence()))
            elif trace_complete and target:
                raise ValueError("native dispatch continued after fixed per-request decode schedule")
            return result
        if target and (not boundary.released or set(scheduled)!=boundary.verified
                       or any(count!=1 for count in target.values())):
            if emit is not None:
                emit(dict(
                    event="decode_dispatch_rejected",before_decode_ordinal=decode_steps+1,
                    pending_native_work_before=pending_before,pending_native_work_after=pending,
                    device_and_host_free_before=free_before,device_and_host_free_after=_free_blocks(manager),
                    target_scheduled_count=len(target),other_scheduled_count=len(scheduled)-len(target),
                    target_scheduled_token_histogram=dict(Counter(target.values())),
                    scheduler_max_num_scheduled_tokens=getattr(scheduler,"max_num_scheduled_tokens",None),
                    requests=[
                        dict(cohort_ordinal=ordinal,initial_placement=placement,
                             verified=rid in boundary.verified,scheduled_tokens=target.get(rid,0),
                             after=_request_progress(scheduler.requests.get(rid)),
                             **(dispatch or {}).get(rid,{}))
                        for ordinal,(rid,(_,placement)) in enumerate(boundary.admitted.items(),1)
                    ],**boundary.evidence(),
                ))
            raise ValueError("staged SSD cohort did not dispatch one full-wave decode step")
        if target:
            decode_steps+=1
            if decode_steps>decode_tokens:
                raise ValueError("staged SSD wave exceeded its fixed decode schedule")
            if emit is not None and decode_steps==decode_tokens:
                status=Counter(getattr(getattr(scheduler.requests.get(rid),"status",None),"name","absent")
                               for rid in boundary.verified)
                final_placement=None
                if not pending and boundary.placement_version==last_placement_version:
                    final_placement=last_placement
                emit(dict(event="trace_complete",scheduled_decode_ordinals=decode_steps,
                          pending_native_work=pending,request_status_counts=dict(status),
                          final_prompt_placement=final_placement,**boundary.evidence()))
        return result

    released_pages=[]

    def verify_changed_prompt_page(manager, rid, page, *, release=None):
        # Preserve the prompt snapshot's fail-closed page checks in O(1) on
        # the mutation path when intermediate full snapshots are disabled.
        if not ingress_only or not boundary.released or rid not in boundary.admitted:
            return
        prompt_length = lengths[boundary.admitted[rid][0]]
        if page * manager.block_size >= prompt_length:
            return
        state = coordinator.request_states.get(rid)
        tokens = prompt_length + dispatched[rid]
        host_block = _mapped_host_block(coordinator, rid, page)
        if (page + 1) * manager.block_size > tokens or state is None or host_block is None:
            raise ValueError("changed prompt page lacks sealed, completed host backing")
        if page in state.valid_pages and page not in state.pending_pages:
            return
        if release is None or not _completed_native_spill(
                coordinator, state, rid, page, host_block, *release):
            raise ValueError("changed prompt page lacks sealed, completed host backing")

    def protect(manager_index, resident_manager):
        native_candidates=resident_manager.reclaimable_pages
        native_release=resident_manager.release_resident_page
        native_adopt=resident_manager.adopt_resident_page
        released=set()
        released_pages.append(released)

        @wraps(native_candidates)
        def candidates():
            return boundary.reclaimable_pages(native_candidates())

        def protected_requests():
            return boundary.protected_request_ids()

        @wraps(native_release)
        def release(rid,page,*args,**kwargs):
            if rid in boundary.admitted and rid not in boundary.verified:
                raise ValueError("native reclaim targeted an unverified SSD page")
            if ((rid,page) in released
                    and resident_manager.get_resident_page(rid,page) is not None):
                raise ValueError("native resident page was released again after an untracked promotion")
            if ingress_only:
                current = resident_manager.get_resident_page(rid, page)
                if current is not None:
                    verify_changed_prompt_page(
                        resident_manager, rid, page,
                        release=(manager_index, current, kwargs.get("expected_block")),
                    )
            block=native_release(rid,page,*args,**kwargs)
            if block is not None and rid in boundary.admitted:
                released.add((rid,page))
                boundary.record_released_page(rid,page)
            return block

        @wraps(native_adopt)
        def adopt(rid,page,block,*args,**kwargs):
            if rid not in boundary.admitted:
                return native_adopt(rid,page,block,*args,**kwargs)
            if rid not in boundary.verified or rid not in scheduler.requests:
                raise ValueError("resident promotion requires a live verified staged import")
            if not dynamic_restore or not authorize_restore(resident_manager,rid,page,block):
                raise ValueError("native resident promotion is not an authorized dynamic restore")
            verify_changed_prompt_page(resident_manager, rid, page)
            adopted=native_adopt(rid,page,block,*args,**kwargs)
            if adopted:
                released.discard((rid,page))
                boundary.record_restored_page(rid)
            return adopted

        resident_manager.reclaimable_pages=candidates
        resident_manager._ssd_candidate_scan_binding=(candidates,native_candidates,protected_requests)
        resident_manager.release_resident_page=release
        resident_manager.adopt_resident_page=adopt

    for manager_index, resident_manager in enumerate(coordinator.resident_managers):
        protect(manager_index, resident_manager)
    manager.allocate_slots=allocate
    scheduler._try_promote_blocked_waiting_request=promote
    scheduler.schedule=schedule
    scheduler._ssd_admission_boundary=boundary
    if persistent:
        def reset_point(new_lengths, *, point_root=None):
            nonlocal boundary,lengths,cohort_ordinals,admission_blocked,last_progress
            nonlocal previous_progress,last_placement_version,last_placement,decode_steps
            nonlocal dispatch_rounds,trace_complete,first_dispatch,attempt,last_failed_admission
            nonlocal verified_resident_backing
            if scheduler.has_requests() or coordinator.has_pending_work():
                raise ValueError("persistent SSD scheduler is not idle")
            new_boundary = AdmissionBoundary(new_lengths, dynamic_restore=dynamic_restore)
            point_backing = publisher(scheduler, new_lengths, native_dispatch=native_dispatch,
                                      persistent=True, plain_resident=plain_resident, point_root=point_root)
            imports_ready=getattr(coordinator,"set_sealed_wave_imports_ready",None)
            if imports_ready is not None:
                imports_ready(False)
            boundary=new_boundary
            verified_resident_backing=point_backing
            scheduler._ssd_admission_boundary=boundary
            scheduler._ssd_all_ready_ns=None
            lengths=new_lengths
            cohort_ordinals={key:i for i,key in enumerate(new_lengths,1)}
            admission_blocked=False
            last_progress=previous_progress=last_placement_version=last_placement=None
            decode_steps=dispatch_rounds=0
            dispatched.clear()
            for pages in released_pages:
                pages.clear()
            trace_complete=False
            first_dispatch=attempt=last_failed_admission=None
            return boundary

        scheduler._ssd_reset_point=reset_point
    return boundary
