"""Drain native in-flight work only at dynamic KV ownership boundaries.

Port of reference/minimax-dynamic/runtime/vllm_dynamic_engine.py. The pinned
engine core is identical in the GLM image, so the source anchors are the same.
"""
from hashlib import sha256
from time import monotonic

PIN = "f990e260cebf0826d08cfd30955c0c7a85b9af00504841b91759ca5bc7b036f6"
PAGE_FENCE_STALLED_SECONDS = 900
DECODE_BACKUP_LEAD_STEPS = 4


def owner(engine):
    result = engine.scheduler.kv_cache_manager.hisparse_coordinator
    if not all(hasattr(result, name) for name in
               ("set_inflight_batches", "process_transition_at_barrier", "needs_drain")):
        raise RuntimeError("dynamic engine requires the fenced coordinator")
    return result


def enter_step(engine, queued):
    control = owner(engine)
    if not getattr(engine, "_glm_dynamic_runtime_recorded", False):
        engine._glm_dynamic_runtime_recorded = True
        control._receipt("engine_runtime", **runtime_receipt(engine))
    control.set_inflight_batches(queued)
    if queued == 0:
        control.process_transition_at_barrier()
    if getattr(control, "sealed_decode_page_fence", False):
        engine._dynamic_transfer_only = False
        if queued == 0 or not control.needs_drain:
            _prepare_decode_pages(engine, control, queued)
        if (getattr(control, "sealed_decode_backup_pages", 0)
                and not control.needs_drain and not engine._dynamic_transfer_only):
            _prepare_decode_backups(engine.scheduler, control)
    return queued == 0 or not control.needs_drain


def _sealed_decode_requests(scheduler, control):
    boundary = getattr(scheduler, "_ssd_admission_boundary", None)
    if (not control._sealed_wave_imports_ready or not control.policy.active_layers
            or boundary is None or not boundary.released or scheduler.num_lookahead_tokens
            or scheduler.vllm_config.speculative_config is not None
            or scheduler.pause_state.name != "UNPAUSED"):
        return ()
    manager = scheduler.kv_cache_manager
    if len(manager.block_pools) != 1 or manager.block_pools[0] is not control._pool:
        return ()
    running = scheduler.running
    if (len(running) > min(scheduler.max_num_scheduled_tokens, scheduler.scheduler_config.max_num_batched_tokens)
            or {req.request_id for req in running} != scheduler.requests.keys()
            or not scheduler.requests.keys() <= boundary.verified):
        return ()
    return running


def _crossing_demand(scheduler, crossing, *, ahead):
    manager = scheduler.kv_cache_manager
    required = 0
    for req in crossing:
        computed = req.num_computed_tokens + ahead
        if (req.num_computed_tokens < req.num_prompt_tokens or req.has_encoder_inputs
                or scheduler.current_step + 1 < req.next_decode_eligible_step
                or req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens != 1
                or computed + scheduler.num_sampled_tokens_per_step >= manager.max_model_len
                or (req.num_output_placeholders and computed + 2 - req.num_output_placeholders
                    >= req.num_prompt_tokens + req.max_tokens)):
            continue
        demand = manager.coordinator.get_num_blocks_to_allocate_by_pool(
            request_id=req.request_id, num_tokens=computed + 1,
            new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0, total_computed_tokens=computed,
            num_local_computed_tokens=computed, num_tokens_main_model=computed + 1,
            hisparse_host_import=req.hisparse_host_import,
        )
        required += demand[0]
    return required


def _page_crossing_demand(scheduler, control):
    """Use the pinned allocator's read-only demand for sealed, single-token decode."""
    running = getattr(scheduler, "running", ())
    block_size = control.resident_managers[0].block_size
    crossing = [req for req in running if req.num_computed_tokens % block_size == 0]
    if not crossing or not _sealed_decode_requests(scheduler, control):
        return 0
    return _crossing_demand(scheduler, crossing, ahead=0)


def _prepare_decode_backups(scheduler, control):
    if control.has_pending_work():
        return
    running = getattr(scheduler, "running", ())
    if not running:
        return
    block_size = control.resident_managers[0].block_size
    crossing = []
    for req in running:
        distance = (-req.num_computed_tokens) % block_size
        if distance < DECODE_BACKUP_LEAD_STEPS:
            return
        if distance == DECODE_BACKUP_LEAD_STEPS:
            crossing.append(req)
    if not crossing or not _sealed_decode_requests(scheduler, control):
        return
    required = _crossing_demand(scheduler, crossing, ahead=DECODE_BACKUP_LEAD_STEPS)
    if required:
        control.plan_sealed_decode_backup(running, required, scheduler_step=scheduler.current_step)


def _prepare_decode_pages(engine, control, queued):
    required = _page_crossing_demand(engine.scheduler, control)
    pool = control._pool
    free_before = pool.get_num_free_blocks()
    if required <= free_before:
        engine._dynamic_page_fence_wait = None
        return
    if not control.has_pending_reclamation() and (queued or not control.has_pending_work()):
        control.reclaim_resident_blocks(control.block_pool_id, required - free_before)
    free_after = pool.get_num_free_blocks()
    if free_after < required and control.has_pending_work():
        if queued:
            control._drain_requested = True
        else:
            # A zero-token schedule still emits the native connector transfers.
            engine._dynamic_transfer_only = True
    progress = (required, free_after, control.policy.epoch, len(control.pending_spills), len(control.spills_to_send))
    previous = getattr(engine, "_dynamic_page_fence_wait", None)
    waiting = free_after < required and control.has_pending_work()
    if previous is not None and previous[0] == progress and waiting:
        if monotonic() - previous[1] >= PAGE_FENCE_STALLED_SECONDS:
            raise TimeoutError("decode page fence made no allocator or spill progress")
        return
    engine._dynamic_page_fence_wait = (progress, monotonic()) if waiting else None
    control._receipt("decode_page_fence", required=required, free_before=free_before, free_after=free_after,
                     inflight=queued, transfer_only=engine._dynamic_transfer_only, pending_spills=progress[3])


def schedule_at_boundary(engine, throttle_prefills):
    scheduler = engine.scheduler
    if not getattr(engine, "_dynamic_transfer_only", False):
        return scheduler.schedule(throttle_prefills)
    prior = scheduler.pause_state
    scheduler._pause_state = type(prior).PAUSED_ALL
    try:
        return scheduler.schedule(throttle_prefills)
    finally:
        scheduler._pause_state = prior


def before_output(engine, queued):
    # Called only after future.result(), before scheduler acknowledgement. A
    # popped but not yet completed future is never counted as retired early.
    owner(engine).set_inflight_batches(queued)


def patch_source(raw):
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("pinned dynamic engine queue source differs")
    source = raw.decode()
    hooks = "from runtime.vllm_glm_dynamic_engine import enter_step, before_output, schedule_at_boundary"
    replacements = [
        ("        # Check for any requests remaining in the scheduler - unfinished,\n",
         f"        {hooks}\n"
         "        enter_step(self, 0)\n"
         "        # Check for any requests remaining in the scheduler - unfinished,\n"),
        ("        deferred_scheduler_output = None\n        if self.scheduler.has_requests():\n",
         "        deferred_scheduler_output = None\n"
         f"        {hooks}\n"
         "        dynamic_schedule = enter_step(self, len(batch_queue))\n"
         "        if dynamic_schedule and self.scheduler.has_requests():\n"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("dynamic engine queue scheduling anchor changed")
        source = source.replace(old, new, 1)
    schedule = "self.scheduler.schedule(self._should_throttle_prefills())"
    if source.count(schedule) != 2:
        raise ValueError("dynamic engine native schedule anchors changed")
    source = source.replace(schedule, "schedule_at_boundary(self, self._should_throttle_prefills())")
    anchor = "        self._process_aborts_queue()\n        engine_core_outputs = self.scheduler.update_from_output(\n"
    if source.count(anchor) != 2:
        raise ValueError("dynamic engine completion anchors changed")
    source = source.replace(anchor, "        before_output(self, 0)\n" + anchor, 1)
    start = source.index("    def step_with_batch_queue(")
    source = source[:start] + source[start:].replace(
        anchor, "        before_output(self, len(batch_queue) + int(deferred_scheduler_output is not None))\n"
        + anchor, 1)
    return source.encode()


def runtime_receipt(engine):
    """Scheduler settings the engine actually resolved, for the clean protocol."""
    config = engine.vllm_config
    compilation = config.compilation_config
    mode = getattr(compilation, "cudagraph_mode", None)
    return dict(async_scheduling=bool(config.scheduler_config.async_scheduling),
                max_num_seqs=config.scheduler_config.max_num_seqs,
                max_concurrent_batches=engine.batch_queue_size,
                cudagraph_mode=getattr(mode, "name", str(mode)),
                cudagraph_capture_sizes=list(getattr(compilation, "cudagraph_capture_sizes", None) or ()))
