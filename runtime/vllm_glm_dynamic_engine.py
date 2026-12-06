"""Drain native GLM in-flight work only at dynamic KV ownership boundaries (fork)."""
from hashlib import sha256

PIN = "f990e260cebf0826d08cfd30955c0c7a85b9af00504841b91759ca5bc7b036f6"


def owner(engine):
    result = engine.scheduler.kv_cache_manager.hisparse_coordinator
    if not all(hasattr(result, name) for name in
               ("set_inflight_batches", "process_transition_at_barrier", "needs_drain")):
        raise RuntimeError("dynamic engine requires the fenced coordinator")
    return result


def enter_step(engine, queued):
    control = owner(engine)
    control.set_inflight_batches(queued)
    if queued == 0:
        control.process_transition_at_barrier()
    return queued == 0 or not control.needs_drain


def before_output(engine, queued):
    # Called only AFTER future.result(), before scheduler ACK processing.
    # A popped-but-not-yet-completed future is never counted as retired early.
    owner(engine).set_inflight_batches(queued)


def patch_source(raw):
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("pinned dynamic engine queue source differs")
    source = raw.decode()
    replacements = [
        ("        # Check for any requests remaining in the scheduler - unfinished,\n",
         "        from runtime.vllm_dynamic_engine import enter_step, before_output\n"
         "        enter_step(self, 0)\n"
         "        # Check for any requests remaining in the scheduler - unfinished,\n"),
        ("        deferred_scheduler_output = None\n        if self.scheduler.has_requests():\n",
         "        deferred_scheduler_output = None\n"
         "        from runtime.vllm_dynamic_engine import enter_step, before_output\n"
         "        dynamic_schedule = enter_step(self, len(batch_queue))\n"
         "        if dynamic_schedule and self.scheduler.has_requests():\n"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError("dynamic engine queue scheduling anchor changed")
        source = source.replace(old, new, 1)
    anchor = "        self._process_aborts_queue()\n        engine_core_outputs = self.scheduler.update_from_output(\n"
    if source.count(anchor) != 2:
        raise ValueError("dynamic engine completion anchors changed")
    source = source.replace(anchor, "        before_output(self, 0)\n" + anchor, 1)
    start = source.index("    def step_with_batch_queue(")
    source = source[:start] + source[start:].replace(
        anchor, "        before_output(self, len(batch_queue) + int(deferred_scheduler_output is not None))\n" + anchor, 1)
    return source.encode()
