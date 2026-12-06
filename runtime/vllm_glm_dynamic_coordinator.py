"""Dynamic GLM-5.3 control plane over one native HiSparse coordinator.

Port of the MiniMax dynamic coordinator (reference/minimax-dynamic) to frozen
unequal tiers. Allocation position p is the p-th layer of the frozen order and
owns one resident and one hot group. Tier t offloads positions below
``tiers[t]``; the policy moves between tiers and this class migrates pages.
"""
from dataclasses import dataclass
from hashlib import sha256
import logging
from pathlib import Path
import re
from time import monotonic, monotonic_ns

from runtime import vllm_glm_dynamic_manifest as dm
from runtime.vllm_glm_dynamic_policy import Pressure, TierPolicy
from runtime.vllm_glm_dynamic_transfer import RestorePage, restore_failure_id

LOG = logging.getLogger("vllm.hisparse.glm_dynamic.coordinator")
SPILL_DEADLINE_SECONDS = 120


@dataclass(frozen=True)
class DynamicCommand:
    page_transfers: list
    restore_pages: tuple[RestorePage, ...]
    route_layers: tuple[int, ...]
    epoch: int
    tier: int


@dataclass
class _Restore:
    command: RestorePage
    request_state: object
    host_block: object
    block: object


def make_hot_manager_class(base):
    require_hot = base.require_hot
    get_required = base.get_num_required_blocks
    get_import_required = base.get_num_host_import_blocks_to_allocate
    get_required_for_step = base.get_num_blocks_to_allocate
    allocate = base.allocate_new_blocks

    class DynamicHotManager(base):
        def _protected(self):
            owner = getattr(self, "dynamic_owner", None)
            return owner is not None and not owner.group_offloaded(self.dynamic_group_index)

        def require_hot(self, request_id):
            if not self._protected():
                require_hot(self, request_id)

        def get_num_required_blocks(self, request_id):
            return 0 if self._protected() else get_required(self, request_id)

        def get_num_host_import_blocks_to_allocate(self, request_id):
            if self._protected():
                return 0
            owner = getattr(self, "dynamic_owner", None)
            # Native host-import accounting reserves a full hot region even on
            # later decode steps. Only certified sealed-wave decode uses the
            # exact native allocation predicate; reclaim activation stays charged.
            if (owner is not None and getattr(owner, "_exact_sealed_hot_demand", False)
                    and owner._sealed_wave_imports_ready
                    and request_id in self.num_cached_block
                    and request_id in owner.request_states
                    and request_id not in owner._pending_host_imports
                    and request_id not in self.hot_required):
                return 0
            return get_import_required(self, request_id)

        def get_num_blocks_to_allocate(self, *args, **kwargs):
            return 0 if self._protected() else get_required_for_step(self, *args, **kwargs)

        def allocate_new_blocks(self, *args, **kwargs):
            return [] if self._protected() else allocate(self, *args, **kwargs)

    return DynamicHotManager


def make_resident_manager_class(base):
    get_import_required = base.get_num_host_import_blocks_to_allocate
    allocate_import = base.allocate_host_import_blocks

    class DynamicResidentManager(base):
        def _protected(self):
            owner = getattr(self, "dynamic_owner", None)
            return owner is not None and not owner.group_offloaded(self.dynamic_group_index)

        def get_num_host_import_blocks_to_allocate(
            self, request_id, num_tokens, num_local_computed_tokens,
            num_external_computed_tokens, external_import_populates_resident_cache,
        ):
            owner = getattr(self, "dynamic_owner", None)
            if owner is None or not self._protected():
                required = get_import_required(
                    self, request_id, num_tokens, num_local_computed_tokens,
                    num_external_computed_tokens, external_import_populates_resident_cache,
                )
                if (owner is not None and num_external_computed_tokens > 0
                        and external_import_populates_resident_cache):
                    imported = num_local_computed_tokens + num_external_computed_tokens
                    # Native count covers the imported tail only. The same
                    # allocation pass also grows beyond the imported prefix.
                    prior = max(len(self.req_to_blocks.get(request_id, ())), self._page_count(imported))
                    required += max(0, self._page_count(num_tokens) - prior)
                return required
            return len(self._missing_import_pages(
                request_id, max(num_tokens, num_local_computed_tokens + num_external_computed_tokens)))

        def _page_count(self, tokens):
            return (tokens + self.block_size - 1) // self.block_size

        def _missing_import_pages(self, request_id, tokens):
            blocks = self.req_to_blocks.get(request_id, ())
            return [page for page in range(self._page_count(tokens)) if page >= len(blocks) or blocks[page].is_null]

        def allocate_host_import_blocks(
            self, request_id, num_local_computed_tokens, num_external_computed_tokens,
            external_import_populates_resident_cache,
        ):
            owner = getattr(self, "dynamic_owner", None)
            if owner is not None:
                if num_external_computed_tokens > 0:
                    owner.set_sealed_wave_imports_ready(False)
                owner._pending_host_imports.add(request_id)
            if not self._protected():
                return allocate_import(self, request_id, num_local_computed_tokens,
                                       num_external_computed_tokens, external_import_populates_resident_cache)
            if not external_import_populates_resident_cache:
                raise RuntimeError("protected HiSparse layers require full resident imports")
            tokens = num_local_computed_tokens + num_external_computed_tokens
            missing = self._missing_import_pages(request_id, tokens)
            blocks = self.req_to_blocks[request_id]
            blocks.extend([self._null_block] * (self._page_count(tokens) - len(blocks)))
            for page, block in zip(missing, self.block_pool.get_new_blocks(len(missing)), strict=True):
                blocks[page] = block
                if self._record_new_block_ids:
                    self.new_block_ids.append(block.block_id)

    return DynamicResidentManager


def _pin_candidate_scan(module):
    name = "vllm.v1.core.single_type_kv_cache_manager"
    expected = "687320e8a2309bdca8c3ba500bae1a4f78d4a70f9786380aca6fac901ac111f0"
    resident = module.HiSparseResidentManager
    if module.__name__ != name or resident.__module__ != name:
        raise ValueError("linear candidate scan requires the pinned native manager class")
    origin = Path(module.__file__).resolve()
    methods = tuple(resident.__dict__.get(key) for key in ("reclaimable_pages", "get_resident_page"))
    if (sha256(origin.read_bytes()).hexdigest() != expected
            or any(not hasattr(method, "__code__") or Path(method.__code__.co_filename).resolve() != origin
                   for method in methods)):
        raise ValueError("linear candidate scan requires the pinned native manager source")
    resident._candidate_scan_methods = methods


def install_manager_hooks(module, *, attest_candidate_scan=False):
    """Wrap registered native manager classes and leave unbound instances native."""
    if attest_candidate_scan:
        _pin_candidate_scan(module)
    for base, factory in ((module.HiSparseHotManager, make_hot_manager_class),
                          (module.HiSparseResidentManager, make_resident_manager_class)):
        if base.__dict__.get("_dynamic_manager_hooks", False):
            continue
        for name, method in vars(factory(base)).items():
            if callable(method):
                setattr(base, name, method)
        base._dynamic_manager_hooks = True


def _count_restore_nulls(block_lists, limit):
    """Return the exact count when feasible, or the first infeasible count."""
    count = 0
    for blocks in block_lists:
        for block in blocks:
            if block.is_null:
                count += 1
                if count > limit:
                    return count
    return count


def _native_candidate_pages(manager):
    return sorted((rid, page) for rid, page in manager.reclaimable_pages()
                  if manager.get_resident_page(rid, page).ref_cnt == 1)


def _linear_candidate_pages(manager):
    methods = type(manager).__dict__.get("_candidate_scan_methods")
    if methods is None:
        raise ValueError("linear candidate scan requires unmodified pinned resident methods")
    candidates_method = manager.reclaimable_pages
    protected = ()
    if getattr(candidates_method, "__func__", None) is not methods[0]:
        from benchmarks import vllm_hma_admission_boundary as boundary

        # Only the staged-admission wrapper exposes its native method and live protection.
        binding_of = getattr(boundary, "candidate_scan_binding", None)
        binding = binding_of(manager) if binding_of is not None else None
        if binding is None:
            return _native_candidate_pages(manager)
        candidates_method, live_protection = binding
        protected = live_protection()
    if (getattr(candidates_method, "__func__", None) is not methods[0]
            or getattr(manager.get_resident_page, "__func__", None) is not methods[1]):
        return _native_candidate_pages(manager)
    candidates = []
    for rid in sorted(manager.req_to_blocks):
        if rid in protected:
            continue
        blocks = manager.req_to_blocks[rid]
        # The pinned native resident manager retains the last two pages.
        for page in range(max(0, len(blocks) - 2)):
            block = blocks[page]
            if not block.is_null and block.ref_cnt == 1:
                candidates.append((rid, page))
    return candidates


LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def make_coordinator_class(base, manifest, *, force_plan=None):
    switches, thresholds = manifest.switches, manifest.thresholds
    order, tiers, world_size = manifest.layer_order, manifest.tiers, manifest.tp_size
    batch_margin = switches["active_reclaim_batch_margin_blocks"]
    sealed_margin = switches["sealed_decode_margin_blocks"]
    sealed_prewarm = switches["sealed_decode_prewarm_requests"]
    decode_backup = switches["sealed_decode_backup_pages"]
    inflight_native = switches["active_reclaim_inflight_native"]
    short_circuit_restore = switches["restore_count_short_circuit"]
    linear_candidate_scan = switches["candidate_page_linear_scan"]
    hold_tier = switches["hold_tier"]
    forced_steps = tuple(force_plan["steps"]) if force_plan else ()
    if hold_tier and forced_steps:
        raise ValueError("a held-tier control cannot take forced transitions")

    class DynamicCoordinator(base):
        supports_staged_restore = True

        def __init__(self, kv_cache_config, managers, max_model_len):
            super().__init__(kv_cache_config, managers, max_model_len)
            self.manifest = manifest
            self.policy = TierPolicy(
                order, tiers, initial_tier=manifest.initial_tier, max_up_tiers=thresholds["max_up_tiers"],
                reserve_blocks=thresholds["reserve_blocks"], low_watermark_blocks=thresholds["low_watermark_blocks"],
                dwell_steps=thresholds["dwell_steps"])
            self._tp_size = world_size
            pairs = tuple(zip(kv_cache_config.kv_cache_groups, managers, strict=True))
            self._resident = self._bind_layers(pairs, self.resident_managers)
            self._hot = self._bind_layers(pairs, self.hot_managers)
            self._pool = self._resident[0][1].block_pool
            if (self.host_manager is None or not self.pages_per_host_block
                    or any(manager.block_pool is not self._pool for _, manager in self._resident + self._hot)):
                raise ValueError("dynamic HiSparse requires host backing and one shared GPU block pool")
            self._spill_releases = {}
            self._restore_reservations = {}
            self._restore_to_send = ()
            self._restore_counts = {}
            self._restore_failures = {}
            self._restore_started = False
            self._adopting_restore = None
            self._activating = None
            self._pending_host_imports = set()
            self._sealed_wave_imports_ready = False
            self._exact_sealed_hot_demand = switches["exact_sealed_hot_demand"]
            self.sealed_decode_page_fence = switches["sealed_decode_page_fence"]
            self.sealed_decode_backup_pages = decode_backup
            self._growth_required_free = None
            self._active_required_free = {}
            self._transition = None
            self._managed_barrier = False
            self._inflight_batches = 0
            self._drain_requested = False
            self._deferred_required_free = None
            self._forced = list(forced_steps)
            self._force_due = False
            self._step = 0
            self._last_decision = None
            self.inflight_native_reclaim_stats = dict(
                calls=0, released_pages=0, fully_satisfied=0, partial_fallbacks=0,
                zero_release_fallbacks=0, max_queued_before_schedule=0) if inflight_native else None
            self._receipt("bind", tiers=list(tiers), groups_per_role=len(self._resident),
                          forced_steps=len(self._forced), tp=world_size, switches=switches,
                          thresholds=thresholds)

        def _receipt(self, event, **fields):
            record = dict(event=f"glm_dynamic_{event}", manifest_digest=manifest.digest,
                          monotonic_ns=monotonic_ns(), scheduler_step=self._step,
                          tier=self.policy.tier, S=self.policy.active_layers, epoch=self.policy.epoch, **fields)
            LOG.info("%s", dm.emit("scheduler", record))
            return record

        def _bind_layers(self, pairs, selected):
            matched = {}
            for index, (group, manager) in enumerate(pairs):
                if not any(manager is candidate for candidate in selected):
                    continue
                ids = [LAYER.search(name) for name in group.layer_names]
                if len(ids) != 1 or ids[0] is None or int(ids[0][1]) not in order:
                    raise ValueError("dynamic GLM groups must hold exactly one physical layer")
                position = order.index(int(ids[0][1]))
                if position in matched:
                    raise ValueError("duplicated dynamic GLM layer group")
                matched[position] = (index, manager)
                manager.dynamic_owner = self
                manager.dynamic_group_index = position
            if len(matched) != len(order):
                raise ValueError("dynamic GLM requires a resident and a hot group for each of the 78 layers")
            return tuple(matched[position] for position in range(len(order)))

        @property
        def route_layers(self):
            return self.policy.offload_layers()

        @property
        def pending_route_layers(self):
            proposal = self.policy.pending
            return proposal.offload_layers if proposal else self.route_layers

        def group_offloaded(self, position):
            return position == self._activating or position < self.policy.active_layers

        def _positions(self, tranche):
            return range(tiers[tranche], tiers[tranche + 1])

        def set_inflight_batches(self, count):
            """Register the engine queue depth before scheduling or acknowledging."""
            if type(count) is not int or count < 0:
                raise ValueError("in-flight batch count must be a nonnegative integer")
            self._managed_barrier = True
            self._inflight_batches = count

        @property
        def needs_drain(self):
            """Stop enqueuing until old batches and migration have retired."""
            return bool(self._drain_requested or self._force_due or self.policy.pending or self._spill_releases
                        or self._active_required_free or self._restore_reservations
                        or self._deferred_required_free is not None)

        def _require_drained(self):
            if self._inflight_batches:
                raise RuntimeError("dynamic KV mutation requires an empty engine batch queue")

        def _start(self, proposal, *, required, forced=None):
            self._transition = dict(proposal=proposal, **{"from": self.policy.tier},
                                    free=self._pool.get_num_free_blocks(), required=required, reclaimed=0,
                                    hot_released=0, spills=set(), restore=0, started_ns=monotonic_ns(),
                                    started=monotonic(), forced=forced)
            self._log_transition("propose")

        def _maybe_force(self):
            if (not self._force_due or self.policy.pending is not None or self._spill_releases
                    or self._restore_started or self._pending_host_imports or super().has_pending_work()):
                return
            self._force_due = False
            step = self._forced.pop(0)
            proposal = self.policy.force(step["tier"])
            self._start(proposal, required=0, forced=step)
            if proposal.tier > self.policy.tier:
                self._growth_required_free = None

        def process_transition_at_barrier(self):
            """Advance acknowledged work before the engine schedules at depth zero."""
            self._require_drained()
            self._maybe_force()
            allocator_pressure = self._drain_requested
            self._drain_requested = False
            self._apply_verified_spill_releases()
            proposal = self.policy.pending
            if proposal is None:
                self._service_deferred_reclaim()
                return
            if proposal.tier > self.policy.tier:
                self._advance_growth()
            elif self._restore_failures:
                self._abort_failed_restore()
            elif not self._restore_started:
                if allocator_pressure and self._transition["forced"] is None:
                    self.abort_restore(detail="allocator_pressure_before_dispatch")
                    self._service_deferred_reclaim()
                    return
                self._check_restore_proposal()
                self._begin_restore(proposal)
            else:
                self._maybe_finish_restore()
            self._service_deferred_reclaim()

        def _service_deferred_reclaim(self):
            # Queue draining is only a safety fence, not reclamation. Keep the
            # absolute allocation target until earlier migration has retired.
            self._require_drained()
            target = self._deferred_required_free
            if target is None:
                return
            remaining = target - self._pool.get_num_free_blocks()
            if remaining <= 0:
                self._deferred_required_free = None
                return
            if self.policy.pending is not None or self._spill_releases:
                return
            self._deferred_required_free = None
            self.reclaim_resident_blocks(self.block_pool_id, remaining)

        def _log_transition(self, action, *, detail=None):
            transition = self._transition
            proposal = transition["proposal"]
            now = monotonic_ns()
            forced = transition["forced"]
            self._receipt(
                "transition", action=action, elapsed_from_proposal_ms=(now - transition["started_ns"]) / 1e6,
                proposal_epoch=proposal.epoch, from_tier=transition["from"], target_tier=proposal.tier,
                target_S=proposal.target, reason=proposal.reason, detail=detail,
                forced_at_step=forced["at_step"] if forced else None,
                offload_layers=list(proposal.offload_layers), free_blocks=self._pool.get_num_free_blocks(),
                free_blocks_at_proposal=transition["free"], required_blocks=transition["required"],
                reserve_blocks=self.policy.reserve_blocks, active_reclaim_batch_margin_blocks=batch_margin,
                reclaimed_blocks=transition["reclaimed"], hot_blocks_released=transition["hot_released"],
                hostcopy_pages=len(transition["spills"]), restore_pages=transition["restore"],
                sealed_wave_ready=self._sealed_wave_imports_ready,
                inflight_native_reclaim=dict(self.inflight_native_reclaim_stats or {}))

        def _settle_transition(self, *, detail=None):
            proposal = self.policy.pending
            if detail is None:
                self.policy.commit(proposal.epoch, migration_complete=True)
                self._log_transition("commit")
            else:
                self.policy.abort(proposal.epoch)
                self._log_transition("abort", detail=detail)
            self._transition = None

        def _candidate_pages(self, position):
            manager = self._resident[position][1]
            if linear_candidate_scan:
                return _linear_candidate_pages(manager)
            return _native_candidate_pages(manager)

        def _host_page(self, rid, page):
            index, offset = divmod(page, self.pages_per_host_block)
            blocks = self.host_manager.req_to_blocks.get(rid, ())
            if index >= len(blocks) or blocks[index].is_null:
                return None
            return blocks[index], offset

        def _check_missing(self):
            for position, (_, manager) in enumerate(self._resident):
                for rid, blocks in manager.req_to_blocks.items():
                    if rid in self._pending_host_imports:
                        continue
                    state = self.request_states.get(rid)
                    for page, block in enumerate(blocks):
                        if not block.is_null:
                            continue
                        if not self.group_offloaded(position):
                            raise RuntimeError("protected layer unexpectedly lost its resident page")
                        if state is None or page not in state.valid_pages or self._host_page(rid, page) is None:
                            raise RuntimeError("missing resident page lacks verified host backing")
                        if not self._hot[position][1].has_hot(rid):
                            raise RuntimeError("request with host-only history lacks its native hot allocation")

        def _hot_cost(self, position, pages):
            hot = self._hot[position][1]
            return sum(hot.get_num_required_blocks(rid) if self.group_offloaded(position) else
                       hot.blocks_per_request - len(hot.req_to_blocks.get(rid, ()))
                       for rid in {rid for rid, _ in pages})

        def _take_pages(self, position, valid, spillable, net_budget):
            """Select only enough pages to pay activation and cover the shortage."""
            by_request = {}
            for page in valid + spillable:
                by_request.setdefault(page[0], []).append(page)
            choices = []
            for rid, pages in by_request.items():
                cost = self._hot_cost(position, [(rid, 0)])
                if len(pages) > cost:
                    choices.append((cost, -len(pages), rid, pages))
            selected = []
            remaining = net_budget
            for cost, _, _, pages in sorted(choices):
                if remaining <= 0:
                    break
                chosen = pages[:cost + remaining]
                selected.extend(chosen)
                remaining -= len(chosen) - cost
            valid_set = set(valid)
            return ([page for page in selected if page in valid_set],
                    [page for page in selected if page not in valid_set])

        def _release_valid(self, position, pages):
            self._require_drained()
            manager = self._resident[position][1]
            hot = self._hot[position][1]
            cost = self._hot_cost(position, pages)
            if not pages or len(pages) <= cost or self._pool.get_num_free_blocks() + len(pages) < cost:
                return 0
            before = self._pool.get_num_free_blocks()
            for rid, page in pages:
                block = manager.get_resident_page(rid, page)
                if (block is None or block.ref_cnt != 1 or self._host_page(rid, page) is None
                        or page not in self.request_states[rid].valid_pages):
                    raise RuntimeError("dynamic page lost its exclusive GPU or verified host backing")
            for rid, page in pages:
                manager.release_resident_page(rid, page)
            self._activating = position
            try:
                for rid in sorted({rid for rid, _ in pages}):
                    hot.activate_hot(rid)
                    if not hot.has_hot(rid):
                        raise RuntimeError("dynamic hot activation did not allocate all required blocks")
                    self.block_table_updates.add(rid)
            finally:
                self._activating = None
            return self._pool.get_num_free_blocks() - before

        def _split_candidates(self, position, *, allow_spill=True):
            valid, spillable = [], []
            for rid, page in self._candidate_pages(position):
                if rid in self._pending_host_imports:
                    continue
                state = self._get_request_state(rid)
                if self._host_page(rid, page) is None:
                    continue
                if page in state.valid_pages:
                    valid.append((rid, page))
                elif allow_spill and (page in state.pending_pages or all(
                        manager.get_resident_page(rid, page) is not None for _, manager in self._resident)):
                    spillable.append((rid, page))
            return valid, spillable

        def _schedule_spills(self, position, pages):
            for rid, page in pages:
                state = self._get_request_state(rid)
                transfer = state.pending_pages.get(page)
                if transfer is None:
                    if len(self.spills_to_send) >= self.max_spill_pages:
                        break
                    if not self._plan_spill(rid, page, release_after=False, after_forward=False):
                        raise RuntimeError("native nonreleasing spill plan failed")
                    transfer = state.pending_pages[page]
                if self.pending_spills[transfer].release_after:
                    raise RuntimeError("dynamic release cannot reuse a native all-group release")
                self._spill_releases.setdefault(transfer, set()).add((position, rid, page, id(state)))
                if self._transition is not None:
                    self._transition["spills"].add(transfer)

        def _advance_growth(self):
            self._require_drained()
            proposal = self.policy.pending
            if proposal is None or proposal.tier <= self.policy.tier:
                return
            transition = self._transition
            forced = transition["forced"] is not None
            growth_spills = transition["spills"] & set(self._spill_releases)
            if growth_spills:
                # Native in-flight copies retain their source blocks. Wait for
                # them, but never past the deadline: the old tier stays in force.
                if monotonic() - transition["started"] > SPILL_DEADLINE_SECONDS:
                    for transfer in growth_spills:
                        self._spill_releases.pop(transfer, None)
                    self._settle_transition(detail="spill_deadline_exceeded")
                return
            if self._spill_releases:
                return
            start, stop = self.policy.active_layers, proposal.target
            if forced:
                # Controlled transitions move real payload: every reclaimable
                # page of the entering layers whose release pays for its hot
                # region leaves the GPU after its host copy is durable.
                targets = [(p, *self._split_candidates(p)) for p in range(start, stop)]
                if any(spillable for _, _, spillable in targets):
                    for position, _, spillable in targets:
                        self._schedule_spills(position, spillable)
                    return
                for position, valid, _ in targets:
                    selected, _ = self._take_pages(position, valid, [], len(valid))
                    if selected:
                        self._transition["reclaimed"] += self._release_valid(position, selected)
                self._settle_transition()
                return
            shortage = self._growth_required_free - self._pool.get_num_free_blocks()
            if shortage <= 0:
                self._settle_transition(detail="pressure_cleared")
                return
            targets = []
            for position in range(start, stop):
                valid, spillable = self._split_candidates(position)
                valid, spillable = self._take_pages(position, valid, spillable, shortage)
                selected = valid + spillable
                shortage -= len(selected) - self._hot_cost(position, selected)
                targets.append((position, valid, spillable))
                if shortage <= 0:
                    break
            if shortage <= 0 and position < tiers[proposal.tier - 1]:
                # A smaller tier already covers the demand. No destination or GPU
                # page has changed; reissue so workers keep the old route.
                required = transition["required"]
                self._settle_transition(detail="smaller_growth_sufficient")
                self.observe_pressure(required)
                return
            if batch_margin:
                # The hard demand above picks the tier. Amortize reclamation only
                # inside its last selected layer; the margin cannot buy a tier.
                position, valid, spillable = targets[-1]
                hard_net = len(valid) + len(spillable) - self._hot_cost(position, valid + spillable)
                all_valid, _ = self._split_candidates(position)
                valid, spillable = self._take_pages(position, all_valid, spillable, hard_net + batch_margin)
                targets[-1] = (position, valid, spillable)
            if any(spillable for _, _, spillable in targets):
                for position, _, spillable in targets:
                    self._schedule_spills(position, spillable)
                return
            if any(len(valid) <= self._hot_cost(position, valid) for position, valid, _ in targets if valid):
                self._settle_transition(detail="reclaim_candidates_changed")
                return
            for position, valid, _ in targets:
                if not valid:
                    continue
                reclaimed = self._release_valid(position, valid)
                if reclaimed <= 0:
                    raise RuntimeError("dynamic reclaim failed after validation; stop the worker group")
                self._transition["reclaimed"] += reclaimed
            self._settle_transition()

        def set_sealed_wave_imports_ready(self, ready):
            """The runner owns this gate and revokes it before admitting another wave."""
            if type(ready) is not bool:
                raise ValueError("sealed wave imports readiness must be boolean")
            self._sealed_wave_imports_ready = (inflight_native or self._exact_sealed_hot_demand) and ready

        def _sealed_durable_pages(self, position):
            valid, _ = self._split_candidates(position, allow_spill=False)
            resident = self._resident[position][1]
            return [(rid, page) for rid, page in valid
                    if page not in self.request_states[rid].pending_pages
                    and resident.get_resident_page(rid, page).block_id not in self._shadow_gpu_to_host]

        def plan_sealed_decode_backup(self, running, required, *, scheduler_step):
            """Back already closed decode history before the next exact page crossing."""
            if (not decode_backup or not self._sealed_wave_imports_ready or self.has_pending_work()
                    or self._transition is not None or self._pending_host_imports
                    or self._restore_to_send or self._restore_started):
                return
            free = self._pool.get_num_free_blocks()
            if free >= required:
                return
            active = range(self.policy.active_layers)
            block_size = self.resident_managers[0].block_size
            candidates = []
            for req in running:
                rid = req.request_id
                state = self.request_states.get(rid)
                warm_layers = sum(self._hot[p][1].has_hot(rid) for p in active)
                if state is None or not warm_layers:
                    continue
                end = min(req.num_computed_tokens // block_size, *(
                    len(manager.req_to_blocks.get(rid, ())) - 2 for manager in self.resident_managers))
                for page in range(req.num_prompt_tokens // block_size, end):
                    if page in state.valid_pages or page in state.pending_pages:
                        continue
                    host = self._host_page(rid, page)
                    if host is None or host[0].ref_cnt != 1:
                        continue
                    blocks = (manager.get_resident_page(rid, page) for manager in self.resident_managers)
                    if all(block is not None and block.ref_cnt == 1
                           and block.block_id not in self._shadow_gpu_to_host for block in blocks):
                        candidates.append((rid, page, warm_layers))
            if not candidates:
                return
            ready = 0
            for position in active:
                hot = self._hot[position][1]
                for rid, page in self._sealed_durable_pages(position):
                    if hot.has_hot(rid):
                        ready += 1
                        if free + ready >= required:
                            return
            needed = required - free - ready
            selected = []
            for rid, page, credit in candidates[:min(decode_backup, self.max_spill_pages)]:
                selected.append((rid, page))
                needed -= credit
                if needed <= 0:
                    break
            if needed > 0:
                return
            for rid, page in selected:
                if not self._plan_spill(rid, page, release_after=False, after_forward=True):
                    raise RuntimeError("sealed decode backup lost its validated page mapping")
            self._receipt("sealed_decode_backup", crossing_required=required, free_blocks=free,
                          ready_blocks=ready, pages=len(selected))

        def _prewarm_sealed_decode(self):
            """Pay hot activation with backed pages to extend future in-flight reclaim."""
            start_ns = monotonic_ns()
            before = self._pool.get_num_free_blocks()
            activations = released = hot_blocks = eligible_added = 0
            for position in range(self.policy.active_layers):
                hot = self._hot[position][1]
                by_request = {}
                for rid, page in self._sealed_durable_pages(position):
                    if not hot.has_hot(rid):
                        by_request.setdefault(rid, []).append((rid, page))
                candidates = []
                for rid, pages in by_request.items():
                    cost = hot.get_num_required_blocks(rid)
                    remaining = len(pages) - cost - 1
                    if cost > 0 and remaining > 0:
                        candidates.append((-remaining, rid, cost, pages))
                for remaining, _, cost, pages in sorted(candidates)[:sealed_prewarm - activations]:
                    selected = pages[:cost + 1]
                    if self._release_valid(position, selected) != 1:
                        raise RuntimeError("sealed decode hot activation did not fund its reservation")
                    activations += 1
                    released += len(selected)
                    hot_blocks += cost
                    eligible_added -= remaining
                if activations == sealed_prewarm:
                    break
            self._receipt("sealed_decode_prewarm", activation_limit=sealed_prewarm, activations=activations,
                          resident_pages_released=released, hot_blocks_allocated=hot_blocks,
                          eligible_inflight_pages_added=eligible_added, free_before=before,
                          free_after=self._pool.get_num_free_blocks(), elapsed_ns=monotonic_ns() - start_ns)

        def prepare_sealed_wave_decode(self):
            """Prepare backed pages for reclaim at the first decode boundary."""
            if not (sealed_margin or sealed_prewarm) or not self.policy.active_layers:
                return True
            before = self._pool.get_num_free_blocks()
            if sealed_margin and before >= sealed_margin:
                return True
            if not self._managed_barrier:
                raise RuntimeError("sealed decode headroom requires the managed engine barrier")
            if self.has_pending_work():
                return False
            if self._pending_host_imports or self._restore_to_send or self._restore_started:
                raise RuntimeError("sealed decode headroom observed an unsettled import or restore")
            if self._inflight_batches:
                self._drain_requested = True
                return False
            if sealed_prewarm:
                self._prewarm_sealed_decode()
                return True
            start_ns = monotonic_ns()
            for position in range(self.policy.active_layers):
                selected, _ = self._take_pages(position, self._sealed_durable_pages(position), [],
                                               sealed_margin - self._pool.get_num_free_blocks())
                self._release_valid(position, selected)
                if self._pool.get_num_free_blocks() >= sealed_margin:
                    break
            free = self._pool.get_num_free_blocks()
            self._receipt("sealed_decode_headroom", target_blocks=sealed_margin, free_before=before,
                          free_after=free, net_blocks=free - before, elapsed_ns=monotonic_ns() - start_ns)
            return True

        def _reclaim_active_inflight(self, shortage):
            if (not self._sealed_wave_imports_ready or self.needs_drain
                    or self._transition is not None or self._pending_host_imports
                    or self._restore_to_send or self._restore_started or self.spills_to_send
                    or super().has_pending_work()):
                return 0
            reclaimed = 0
            for position in range(self.policy.active_layers):
                manager = self._resident[position][1]
                hot = self._hot[position][1]
                valid = []
                for rid, page in self._candidate_pages(position):
                    state = self.request_states.get(rid)
                    if (not hot.has_hot(rid) or state is None
                            or page not in state.valid_pages or page in state.pending_pages
                            or self._host_page(rid, page) is None):
                        continue
                    block = manager.get_resident_page(rid, page)
                    if block is None or block.ref_cnt != 1 or block.block_id in self._shadow_gpu_to_host:
                        continue
                    valid.append((rid, page))
                selected, _ = self._take_pages(position, valid, [], shortage - reclaimed)
                for rid, page in selected:
                    block = manager.get_resident_page(rid, page)
                    if manager.release_resident_page(rid, page, expected_block=block) is not block:
                        raise RuntimeError("in-flight active reclaim lost its resident page")
                    self.block_table_updates.add(rid)
                    reclaimed += 1
                    if reclaimed == shortage:
                        return reclaimed
            return reclaimed

        def reclaim_resident_blocks(self, block_pool_id, num_blocks):
            if block_pool_id != self.block_pool_id or num_blocks <= 0:
                return 0
            self.policy.reset_restore_dwell()
            if self._inflight_batches:
                target = self._pool.get_num_free_blocks() + num_blocks
                reclaimed = self._reclaim_active_inflight(num_blocks) if inflight_native else 0
                if inflight_native:
                    stats = self.inflight_native_reclaim_stats
                    stats["calls"] += 1
                    stats["released_pages"] += reclaimed
                    stats["max_queued_before_schedule"] = max(stats["max_queued_before_schedule"],
                                                              self._inflight_batches)
                    if reclaimed == num_blocks:
                        stats["fully_satisfied"] += 1
                    elif reclaimed:
                        stats["partial_fallbacks"] += 1
                    else:
                        stats["zero_release_fallbacks"] += 1
                if reclaimed == num_blocks:
                    return reclaimed
                self._drain_requested = True
                self._deferred_required_free = max(self._deferred_required_free or 0, target)
                return reclaimed
            before = self._pool.get_num_free_blocks()
            required_free = before + num_blocks
            if self._restore_to_send:
                # Scheduler pressure found after the low-watermark check wins over
                # a restore that has not left the control plane.
                self.abort_restore(detail="allocator_pressure_before_dispatch")
                if self._pool.get_num_free_blocks() - before >= num_blocks:
                    return self._pool.get_num_free_blocks() - before
            if self.policy.pending is not None or self._spill_releases:
                # A previous transfer can still be pending after the queue drains.
                # Keep the larger allocator target for after the ACK.
                self._deferred_required_free = max(self._deferred_required_free or 0, required_free)
                return 0
            self._check_missing()
            active = range(self.policy.active_layers)
            for position in active:
                valid, _ = self._split_candidates(position, allow_spill=False)
                remaining = required_free - self._pool.get_num_free_blocks()
                valid_now, _ = self._take_pages(position, valid, [], remaining + batch_margin)
                self._release_valid(position, valid_now)
                if self._pool.get_num_free_blocks() >= required_free:
                    return self._pool.get_num_free_blocks() - before
            for position in active:
                valid, spillable = self._split_candidates(position)
                remaining = required_free - self._pool.get_num_free_blocks()
                _, to_spill = self._take_pages(position, valid, spillable, remaining + batch_margin)
                if to_spill:
                    self._schedule_spills(position, to_spill)
                    if self._spill_releases:
                        self._active_required_free[position] = required_free
                        return self._pool.get_num_free_blocks() - before
            self.observe_pressure(required_free)
            return self._pool.get_num_free_blocks() - before

        def observe_pressure(self, required_blocks=0):
            if hold_tier:
                return self.policy.hold()
            free = self._pool.get_num_free_blocks()
            pending = bool(super().has_pending_work() or self._restore_reservations or self._pending_host_imports)
            count = self.policy.tranches
            reclaim, activation, peak, restore = ([0] * count for _ in range(4))
            if self.policy.pending is None and not pending:
                spare = free - required_blocks - self.policy.reserve_blocks
                current = self.policy.tier
                if free < required_blocks:
                    self._check_missing()
                    for tranche in range(current, count):
                        for position in self._positions(tranche):
                            valid, spillable = self._split_candidates(position)
                            valid, spillable = self._take_pages(position, valid, spillable,
                                                                len(valid) + len(spillable))
                            selected = valid + spillable
                            cost = self._hot_cost(position, selected)
                            reclaim[tranche] += len(selected)
                            activation[tranche] += cost
                            # Host copies are durable before GPU pages are released
                            # to allocate hot blocks; the peak must already be free.
                            peak[tranche] = max(peak[tranche], cost - len(selected))
                elif current and spare >= self.policy.low_watermark_blocks:
                    histories = [blocks for p in self._positions(current - 1)
                                 for blocks in self._resident[p][1].req_to_blocks.values()]
                    if short_circuit_restore:
                        # Only an exact count at or below this limit may advance the
                        # restore dwell. A larger count always resets it.
                        restore[current - 1] = _count_restore_nulls(histories, spare - self.policy.low_watermark_blocks)
                    else:
                        restore[current - 1] = sum(block.is_null for blocks in histories for block in blocks)
            proposal = self.policy.propose(Pressure(
                free, required_blocks, tuple(reclaim), tuple(restore), pending_transfer=pending,
                hot_activation_blocks_by_tranche=tuple(activation), hot_activation_peak_by_tranche=tuple(peak)))
            if proposal.epoch is not None:
                self._last_decision = None
                self._start(proposal, required=required_blocks)
                if proposal.tier > self.policy.tier:
                    self._growth_required_free = required_blocks
                    if not self._inflight_batches:
                        self._advance_growth()
                elif not self._inflight_batches:
                    self._check_restore_proposal()
                    self._begin_restore(proposal)
            elif proposal.reason in ("no_feasible_reclaim", "at_maximum", "restore_capacity_unavailable") \
                    and proposal.reason != self._last_decision:
                # Insufficient capacity keeps the common tier; record why once.
                self._last_decision = proposal.reason
                self._receipt("hold", reason=proposal.reason, free_blocks=free, required_blocks=required_blocks)
            return proposal

        def _check_restore_proposal(self):
            try:
                self._check_missing()
            except RuntimeError:
                self._settle_transition(detail="invalid_residency_before_restore")
                raise

        def update_spills(self, enqueued_counts, completed_counts):
            transforms = self._restore_reservations
            failed = {}
            for transfer, count in completed_counts.items():
                restored = restore_failure_id(transfer)
                if restored is not None:
                    failed[restored] = failed.get(restored, 0) + count
            ours = lambda key: key in transforms or restore_failure_id(key) is not None
            if any(pending.release_after for pending in self.pending_spills.values()):
                raise RuntimeError("native all-group release is unsupported by dynamic HiSparse")
            super().update_spills({k: v for k, v in enqueued_counts.items() if not ours(k)},
                                  {k: v for k, v in completed_counts.items() if not ours(k)})
            for transfer in list(self._spill_releases):
                if transfer in self.pending_spills:
                    continue
                for position, rid, page, state_id in self._spill_releases.pop(transfer):
                    state = self.request_states.get(rid)
                    if state is None or id(state) != state_id:
                        continue
                    if page not in state.valid_pages:
                        raise RuntimeError("native spill completed without publishing the host page")
            if failed:
                self._record_restore_failures(failed)
            self.update_restores({k: v for k, v in completed_counts.items() if k in transforms},
                                 world_size=world_size)
            if not self._managed_barrier:
                self.process_transition_at_barrier()

        def _record_restore_failures(self, failed):
            for transfer, count in failed.items():
                if transfer not in self._restore_reservations or count <= 0:
                    raise ValueError("restore failure refers to no pending restore")
                self._restore_failures[transfer] = self._restore_failures.get(transfer, 0) + count
                if self._restore_failures[transfer] > world_size:
                    raise ValueError("duplicate restore failure acknowledgement")

        def _abort_failed_restore(self):
            # Every rank voted on the same outcome inside the worker restore, so
            # one complete set of failure reports means no rank published pages.
            if any(self._restore_counts.get(t) for t in self._restore_failures):
                raise RuntimeError("TP ranks disagree on the restore outcome; stop the worker group")
            if all(self._restore_failures.get(t) == self._tp_size for t in self._restore_reservations):
                self.abort_restore(detail="worker_restore_failed")

        def _apply_verified_spill_releases(self):
            pending_positions = {item[0] for pages in self._spill_releases.values() for item in pages}
            for position in list(self._active_required_free):
                if position in pending_positions:
                    continue
                required_free = self._active_required_free.pop(position)
                remaining = required_free - self._pool.get_num_free_blocks()
                if remaining <= 0:
                    continue
                valid, _ = self._split_candidates(position, allow_spill=False)
                # The debt remains the hard target, not the optional margin.
                selected, _ = self._take_pages(position, valid, [], remaining + batch_margin)
                self._release_valid(position, selected)

        def _restore_positions(self, proposal):
            return range(tiers[proposal.tier], tiers[self.policy.tier])

        def _begin_restore(self, proposal):
            self._require_drained()
            if self._pending_host_imports:
                self.abort_restore(detail="host_import_before_restore")
                return
            pages = []
            for position in self._restore_positions(proposal):
                group, manager = self._resident[position]
                for rid, blocks in manager.req_to_blocks.items():
                    state = self.request_states.get(rid)
                    for page, block in enumerate(blocks):
                        if not block.is_null:
                            continue
                        source = self._host_page(rid, page)
                        if state is None or page not in state.valid_pages or source is None:
                            self._settle_transition(detail="missing_verified_host_backing")
                            raise RuntimeError("restore requires valid host backing for each missing page")
                        pages.append((group, rid, page, state, source))
            required_free = (self._transition["required"] + self.policy.reserve_blocks
                             + self.policy.low_watermark_blocks + len(pages))
            if required_free > self._pool.get_num_free_blocks():
                self._settle_transition(detail="restore_capacity_changed")
                return
            if not pages:
                self._finish_restore()
                return
            commands = []
            blocks = self._pool.get_new_blocks(len(pages))
            for (group, rid, page, state, (host_block, offset)), block in zip(pages, blocks, strict=True):
                self.host_manager.block_pool.touch([host_block])
                transfer = self.next_spill_id
                self.next_spill_id += 1
                command = RestorePage(transfer, rid, page, host_block.block_id, offset, group, block.block_id)
                self._restore_reservations[transfer] = _Restore(command, state, host_block, block)
                commands.append(command)
            self._restore_to_send = tuple(commands)
            self._transition["restore"] = len(commands)
            self._restore_started = True

        def build_offload_command(self):
            """Called once per scheduler output; it also counts scheduler steps."""
            native = super().build_offload_command()
            # A proposed route is not usable during spill preparation. The worker
            # may replay it only after its resident and hot tables are published.
            command = DynamicCommand(native.page_transfers if native else [], self._restore_to_send,
                                     self.route_layers, self.policy.epoch, self.policy.tier)
            self._restore_to_send = ()
            self._step += 1
            if self._forced and self._step >= self._forced[0]["at_step"]:
                # A due controlled transition drains the queue to reach a barrier.
                self._force_due = True
            return command

        def has_pending_work(self):
            return self.needs_drain or super().has_pending_work()

        def has_pending_reclamation(self):
            proposal = self.policy.pending
            return bool(self._drain_requested or self._spill_releases or self._active_required_free
                        or self._deferred_required_free is not None
                        or (proposal and proposal.tier > self.policy.tier)
                        or super().has_pending_reclamation())

        def complete_host_import(self, request_id, num_computed_tokens):
            super().complete_host_import(request_id, num_computed_tokens)
            self._pending_host_imports.discard(request_id)

        def free(self, request_id):
            self._pending_host_imports.discard(request_id)
            self.block_table_updates.discard(request_id)
            super().free(request_id)

        def update_restores(self, completed_counts, *, world_size: int):
            if world_size != self._tp_size:
                raise ValueError("restore completion requires the configured native TP size")
            if self._restore_to_send and completed_counts:
                raise RuntimeError("restore acknowledgements arrived before dispatch")
            updated = self._restore_counts.copy()
            for transfer, count in completed_counts.items():
                if (transfer not in self._restore_reservations or type(count) is not int or count <= 0
                        or updated.get(transfer, 0) + count > world_size):
                    raise ValueError("invalid or duplicate restore completion")
                updated[transfer] = updated.get(transfer, 0) + count
            self._restore_counts = updated
            if not self._managed_barrier:
                self._maybe_finish_restore()

        def _maybe_finish_restore(self):
            if self._restore_failures:
                self._abort_failed_restore()
            elif self._restore_reservations and all(
                    self._restore_counts.get(t) == self._tp_size for t in self._restore_reservations):
                self._finish_restore()

        def is_verified_restore_adoption(self, manager, request_id, page_idx, block):
            """Authorize only the exact page being published by the TP restore."""
            reservation = self._adopting_restore
            if reservation is None or self._inflight_batches:
                return False
            command = reservation.command
            return (request_id == command.request_id and page_idx == command.page_idx
                    and manager is self.managers[command.group_index] and block is reservation.block
                    and self.request_states.get(request_id) is reservation.request_state
                    and self._restore_reservations.get(command.transfer_id) is reservation
                    and self._restore_counts.get(command.transfer_id) == self._tp_size)

        def _finish_restore(self):
            self._require_drained()
            if self._pending_host_imports:
                self.abort_restore(detail="host_import_during_restore")
                return
            positions = self._restore_positions(self.policy.pending)
            managers = {self._resident[p][0]: self._resident[p][1] for p in positions}
            adopt = []
            for reservation in self._restore_reservations.values():
                command = reservation.command
                if self.request_states.get(command.request_id) is reservation.request_state:
                    blocks = managers[command.group_index].req_to_blocks.get(command.request_id, ())
                    if command.page_idx >= len(blocks) or not blocks[command.page_idx].is_null:
                        raise RuntimeError("restore destination changed before publication")
                    adopt.append(reservation)
            expected = {(item.command.group_index, item.command.request_id, item.command.page_idx)
                        for item in adopt}
            missing = {(group, rid, page) for group, manager in managers.items()
                       for rid, blocks in manager.req_to_blocks.items()
                       for page, block in enumerate(blocks) if block.is_null}
            if missing != expected:
                # An admission can race a restore. The new pages stay on the old
                # route and are candidates on the next retry.
                self.abort_restore(detail="cohort_changed_during_restore")
                return
            for reservation in adopt:
                command = reservation.command
                self._adopting_restore = reservation
                try:
                    if not managers[command.group_index].adopt_resident_page(
                            command.request_id, command.page_idx, reservation.block):
                        raise RuntimeError("verified restore could not be published; stop the worker group")
                finally:
                    self._adopting_restore = None
                self.block_table_updates.add(command.request_id)
            self._clear_restores({item.command.transfer_id for item in adopt})
            for position in positions:
                hot = self._hot[position][1]
                for rid in sorted(set(hot.req_to_blocks) | hot.hot_required):
                    free_before = self._pool.get_num_free_blocks()
                    self._pool.free_blocks(hot.pop_blocks_for_free(rid))
                    self._transition["hot_released"] += self._pool.get_num_free_blocks() - free_before
                    self.block_table_updates.add(rid)
            self._settle_transition()

        def _clear_restores(self, adopted):
            for transfer, reservation in self._restore_reservations.items():
                if transfer not in adopted:
                    self._pool.free_blocks([reservation.block])
                self.host_manager.block_pool.free_blocks([reservation.host_block])
            self._restore_reservations.clear()
            self._restore_counts.clear()
            self._restore_failures.clear()
            self._restore_to_send = ()
            self._restore_started = False

        def abort_restore(self, *, detail="worker_restore_aborted"):
            """Release reservations only after worker copies have been fenced."""
            self._require_drained()
            proposal = self.policy.pending
            if proposal is None or proposal.tier >= self.policy.tier:
                raise RuntimeError("no restore is pending")
            self._clear_restores(set())
            self._settle_transition(detail=detail)

    return DynamicCoordinator
