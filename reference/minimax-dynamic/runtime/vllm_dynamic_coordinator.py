"""Dynamic MiniMax control plane over one native HiSparse coordinator."""

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from time import monotonic_ns

from runtime.vllm_dynamic_policy import DynamicPolicy, Pressure
from runtime.vllm_dynamic_transfer import RestorePage


LOG = logging.getLogger("vllm.hisparse.dynamic.coordinator")


@dataclass(frozen=True)
class DynamicCommand:
    page_transfers: list
    restore_pages: tuple[RestorePage, ...]
    route_layers: tuple[int, ...]
    epoch: int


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
            # Native host-import accounting reserves a full hot region even
            # on later decode steps. A newly enabled tranche can still have
            # entirely resident requests; allocate_new_blocks does no work
            # for them until require_hot is set. Keep initial/new imports
            # conservative and align only certified sealed-wave decode with
            # that exact native allocation predicate. Reclaim activation uses
            # get_num_required_blocks and remains fully charged separately.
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
                    prior = max(len(self.req_to_blocks.get(request_id, ())),
                                self._page_count(imported))
                    required += max(0, self._page_count(num_tokens) - prior)
                return required
            return len(self._missing_import_pages(
                request_id, max(num_tokens, num_local_computed_tokens + num_external_computed_tokens)
            ))

        def _page_count(self, tokens):
            return (tokens + self.block_size - 1) // self.block_size

        def _missing_import_pages(self, request_id, tokens):
            blocks = self.req_to_blocks.get(request_id, ())
            count = self._page_count(tokens)
            return [page for page in range(count) if page >= len(blocks) or blocks[page].is_null]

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
                return allocate_import(
                    self, request_id, num_local_computed_tokens, num_external_computed_tokens,
                    external_import_populates_resident_cache,
                )
            if not external_import_populates_resident_cache:
                raise RuntimeError("protected HiSparse groups require full resident imports")
            tokens = num_local_computed_tokens + num_external_computed_tokens
            missing = self._missing_import_pages(request_id, tokens)
            blocks = self.req_to_blocks[request_id]
            count = self._page_count(tokens)
            blocks.extend([self._null_block] * (count - len(blocks)))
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
    return sorted(
        (rid, page) for rid, page in manager.reclaimable_pages()
        if manager.get_resident_page(rid, page).ref_cnt == 1
    )


def _linear_candidate_pages(manager):
    methods = type(manager).__dict__.get("_candidate_scan_methods")
    if methods is None:
        raise ValueError("linear candidate scan requires unmodified pinned resident methods")
    candidates_method = manager.reclaimable_pages
    protected = ()
    if getattr(candidates_method, "__func__", None) is not methods[0]:
        from benchmarks.vllm_hma_admission_boundary import candidate_scan_binding

        binding = candidate_scan_binding(manager)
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


def make_coordinator_class(base, config):
    options = dict(config)
    options.pop("version", None)
    order = tuple(options.pop("layer_order"))
    world_size = options.pop("tp_size")
    extra_blocks = options.pop("active_reclaim_extra_blocks", 0)
    batch_margin = options.pop("active_reclaim_batch_margin_blocks", 0)
    sealed_margin = options.pop("sealed_decode_margin_blocks", 0)
    sealed_prewarm = options.pop("sealed_decode_prewarm_requests", 0)
    decode_backup = options.pop("sealed_decode_backup_pages", 0)
    sealed_page_fence = options.pop("sealed_decode_page_fence", False)
    if type(sealed_page_fence) is not bool:
        raise ValueError("sealed_decode_page_fence must be boolean")
    if type(sealed_margin) is not int or sealed_margin < 0:
        raise ValueError("sealed_decode_margin_blocks must be a nonnegative integer")
    if type(batch_margin) is not int or batch_margin < 0:
        raise ValueError("active_reclaim_batch_margin_blocks must be a nonnegative integer")
    if batch_margin and extra_blocks:
        raise ValueError("choose one active reclaim batching policy")
    inflight_native = options.pop("active_reclaim_inflight_native", False)
    if type(inflight_native) is not bool:
        raise ValueError("active_reclaim_inflight_native must be boolean")
    if type(sealed_prewarm) is not int or sealed_prewarm < 0:
        raise ValueError("sealed_decode_prewarm_requests must be a nonnegative integer")
    if sealed_prewarm and (sealed_margin or not sealed_page_fence or not inflight_native):
        raise ValueError("sealed decode prewarm requires in-flight page fencing and no initial free-block target")
    if type(decode_backup) is not int or decode_backup < 0:
        raise ValueError("sealed_decode_backup_pages must be a nonnegative integer")
    if decode_backup and (not sealed_page_fence or not inflight_native):
        raise ValueError("sealed decode backup requires in-flight page fencing")
    short_circuit_restore = options.pop("restore_count_short_circuit", False)
    if type(short_circuit_restore) is not bool:
        raise ValueError("restore_count_short_circuit must be boolean")
    linear_candidate_scan = options.pop("candidate_page_linear_scan", False)
    if type(linear_candidate_scan) is not bool:
        raise ValueError("candidate_page_linear_scan must be boolean")
    exact_hot_demand = options.pop("exact_sealed_hot_demand", False)
    if type(exact_hot_demand) is not bool:
        raise ValueError("exact_sealed_hot_demand must be boolean")
    if type(world_size) is not int or world_size not in (4, 8):
        raise ValueError("dynamic HiSparse requires tp_size=4 or 8")
    if type(extra_blocks) is not int or extra_blocks < 0:
        raise ValueError("active_reclaim_extra_blocks must be a nonnegative integer")

    class DynamicCoordinator(base):
        supports_staged_restore = True

        def __init__(self, kv_cache_config, managers, max_model_len):
            super().__init__(kv_cache_config, managers, max_model_len)
            self.policy = DynamicPolicy(order, **options)
            self._tp_size = world_size
            pairs = tuple(zip(kv_cache_config.kv_cache_groups, managers, strict=True))
            size = self.policy.group_size
            tranches = tuple(frozenset(order[start:start + size]) for start in range(0, 60, size))
            self._resident = self._bind_dynamic_groups(pairs, self.resident_managers, tranches)
            self._hot = self._bind_dynamic_groups(pairs, self.hot_managers, tranches)
            self._pool = self._resident[0][1].block_pool
            if (self.host_manager is None or not self.pages_per_host_block
                    or any(manager.block_pool is not self._pool for _, manager in self._resident + self._hot)):
                raise ValueError("dynamic HiSparse requires host backing and one shared GPU block pool")
            self._spill_releases = {}
            self._restore_reservations = {}
            self._restore_to_send = ()
            self._restore_counts = {}
            self._restore_started = False
            self._adopting_restore = None
            self._activating_tranche = None
            self._pending_host_imports = set()
            self._sealed_wave_imports_ready = False
            self._exact_sealed_hot_demand = exact_hot_demand
            self.sealed_decode_page_fence = sealed_page_fence
            self.sealed_decode_backup_pages = decode_backup
            self._growth_required_free = None
            self._active_required_free = {}
            self._transition = None
            self._managed_barrier = False
            self._inflight_batches = 0
            self._drain_requested = False
            self._deferred_required_free = None
            self.active_reclaim_extra_released_blocks = 0
            self.inflight_native_reclaim_stats = dict(
                calls=0,released_pages=0,fully_satisfied=0,partial_fallbacks=0,
                zero_release_fallbacks=0,max_queued_before_schedule=0,
            ) if inflight_native else None

        def _bind_dynamic_groups(self, pairs, selected, tranches):
            matched = {}
            for index, (group, manager) in enumerate(pairs):
                if not any(manager is candidate for candidate in selected):
                    continue
                ids = [re.search(r"(?:^|\.)layers\.(\d+)\.", name) for name in group.layer_names]
                if any(match is None for match in ids):
                    raise ValueError("dynamic HiSparse requires physical MiniMax layer names")
                layers = frozenset(int(match[1]) for match in ids)
                if len(layers) != len(ids) or layers not in tranches:
                    raise ValueError("dynamic group layers do not match the configured tranches")
                tranche = tranches.index(layers)
                if tranche in matched:
                    raise ValueError("duplicated dynamic tranche")
                matched[tranche] = (index, manager)
                manager.dynamic_owner = self
                manager.dynamic_group_index = tranche
            if len(matched) != len(tranches):
                raise ValueError("dynamic HiSparse requires a resident and hot group per tranche")
            return tuple(matched[index] for index in range(len(tranches)))

        @property
        def route_layers(self):
            return tuple(sorted(order[:self.policy.active_layers]))

        @property
        def pending_route_layers(self):
            proposal = self.policy.pending
            return proposal.offload_layers if proposal else self.route_layers

        def group_offloaded(self, tranche):
            return (tranche == self._activating_tranche
                    or tranche * self.policy.group_size < self.policy.active_layers)

        def set_inflight_batches(self, count):
            """Register the engine queue depth before scheduling or acknowledging."""
            if type(count) is not int or count < 0:
                raise ValueError("in-flight batch count must be a nonnegative integer")
            self._managed_barrier = True
            self._inflight_batches = count

        @property
        def needs_drain(self):
            """Stop enqueuing until the old batches and migration have retired."""
            return bool(self._drain_requested or self.policy.pending or self._spill_releases
                        or self._active_required_free or self._restore_reservations
                        or self._deferred_required_free is not None)

        def _require_drained(self):
            if self._inflight_batches:
                raise RuntimeError("dynamic KV mutation requires an empty engine batch queue")

        def process_transition_at_barrier(self):
            """Advance acknowledged work before the engine schedules at depth zero."""
            self._require_drained()
            allocator_pressure = self._drain_requested
            self._drain_requested = False
            self._apply_verified_spill_releases()
            proposal = self.policy.pending
            if proposal is None:
                self._service_deferred_reclaim()
                return
            if proposal.target > self.policy.active_layers:
                self._advance_growth()
            elif not self._restore_started:
                if allocator_pressure:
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
            # absolute allocation target until earlier migration has retired,
            # then service it before the scheduler can repeat the same failure.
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
            # A new spill/proposal owns its own absolute target. If no reclaim
            # is feasible, do not retain impossible debt and spin indefinitely.
            self._deferred_required_free = None
            self.reclaim_resident_blocks(self.block_pool_id, remaining)

        def _log_transition(self, action, *, detail=None):
            transition = self._transition
            proposal = transition["proposal"]
            now = monotonic_ns()
            receipt = {
                "event": "vllm_hisparse_dynamic_transition", "action": action,
                "monotonic_ns": now,
                "elapsed_from_proposal_ms": (now - transition["started_ns"]) / 1e6,
                "epoch": proposal.epoch, "from": transition["from"], "target": proposal.target,
                "reason": proposal.reason, "detail": detail, "offload_layers": proposal.offload_layers,
                "free_blocks": self._pool.get_num_free_blocks(),
                "free_blocks_at_proposal": transition["free"],
                "required_blocks": transition["required"],
                "reserve_blocks": self.policy.reserve_blocks,
                "active_reclaim_batch_margin_blocks": batch_margin,
                "reclaimed_blocks": transition["reclaimed"],
                "hot_blocks_released": transition["hot_released"],
                "hostcopy_pages": len(transition["spills"]),
                "restore_pages": transition["restore"],
            }
            LOG.info("%s", json.dumps(receipt, sort_keys=True))

        def _settle_transition(self, *, detail=None):
            proposal = self.policy.pending
            if detail is None:
                self.policy.commit(proposal.epoch, migration_complete=True)
                self._log_transition("commit")
            else:
                self.policy.abort(proposal.epoch)
                self._log_transition("abort", detail=detail)
            self._transition = None

        def _candidate_pages(self, tranche):
            manager = self._resident[tranche][1]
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
            for tranche, (_, manager) in enumerate(self._resident):
                for rid, blocks in manager.req_to_blocks.items():
                    if rid in self._pending_host_imports:
                        continue
                    state = self.request_states.get(rid)
                    for page, block in enumerate(blocks):
                        if not block.is_null:
                            continue
                        if not self.group_offloaded(tranche):
                            raise RuntimeError("protected group unexpectedly lost its resident page")
                        if (state is None or page not in state.valid_pages
                                or self._host_page(rid, page) is None):
                            raise RuntimeError("missing resident page lacks verified host backing")
                        if not self._hot[tranche][1].has_hot(rid):
                            raise RuntimeError("request with host-only history lacks its native hot allocation")

        def _hot_cost(self, tranche, pages):
            hot = self._hot[tranche][1]
            return sum(hot.get_num_required_blocks(rid) if self.group_offloaded(tranche) else
                       hot.blocks_per_request - len(hot.req_to_blocks.get(rid, ()))
                       for rid in {rid for rid, _ in pages})

        def _take_pages(self, tranche, valid, spillable, net_budget):
            """Select only enough pages to pay activation and cover the shortage."""
            by_request = {}
            for page in valid + spillable:
                by_request.setdefault(page[0], []).append(page)
            choices = []
            for rid, pages in by_request.items():
                cost = self._hot_cost(tranche, [(rid, 0)])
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

        def _release_valid(self, tranche, pages):
            self._require_drained()
            manager = self._resident[tranche][1]
            hot = self._hot[tranche][1]
            cost = self._hot_cost(tranche, pages)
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
            self._activating_tranche = tranche
            try:
                for rid in sorted({rid for rid, _ in pages}):
                    hot.activate_hot(rid)
                    if not hot.has_hot(rid):
                        raise RuntimeError("dynamic hot activation did not allocate all required blocks")
                    self.block_table_updates.add(rid)
            finally:
                self._activating_tranche = None
            return self._pool.get_num_free_blocks() - before

        def _split_candidates(self, tranche, *, allow_spill=True):
            valid, spillable = [], []
            for rid, page in self._candidate_pages(tranche):
                if rid in self._pending_host_imports:
                    continue
                state = self._get_request_state(rid)
                if self._host_page(rid, page) is None:
                    continue
                if page in state.valid_pages:
                    valid.append((rid, page))
                elif allow_spill and (page in state.pending_pages or all(
                    manager.get_resident_page(rid, page) is not None for _, manager in self._resident
                )):
                    spillable.append((rid, page))
            return valid, spillable

        def _schedule_spills(self, tranche, pages):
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
                self._spill_releases.setdefault(transfer, set()).add((tranche, rid, page, id(state)))
                if self._transition is not None:
                    self._transition["spills"].add(transfer)

        def _advance_growth(self):
            self._require_drained()
            proposal = self.policy.pending
            if proposal is None or proposal.target <= self.policy.active_layers:
                return
            if self._spill_releases:
                # Native in-flight copies retain their source blocks. Those
                # pages do not appear in the current exclusive-block scan.
                # Wait for this batch instead of replacing them with new I/O.
                return
            size = self.policy.group_size
            start, stop = self.policy.active_layers // size, proposal.target // size
            shortage = self._growth_required_free - self._pool.get_num_free_blocks()
            if shortage <= 0:
                self._settle_transition(detail="pressure_cleared")
                return
            targets = []
            for tranche in range(start, stop):
                valid, spillable = self._split_candidates(tranche)
                valid, spillable = self._take_pages(tranche, valid, spillable, shortage)
                selected = valid + spillable
                shortage -= len(selected) - self._hot_cost(tranche, selected)
                targets.append((tranche, valid, spillable))
                if shortage <= 0:
                    break
            if len(targets) < stop - start:
                # No destination allocation or GPU page release has occurred.
                # Reissue from current pressure with a fresh epoch so worker
                # routing remains at the old committed level throughout.
                required = self._transition["required"]
                self._settle_transition(detail="smaller_growth_sufficient")
                self.observe_pressure(required)
                return
            if batch_margin:
                # Decide the route using hard demand above. Amortize reclamation
                # only inside its last selected tranche; a soft margin may not
                # buy another tranche or become an allocation requirement.
                tranche, valid, spillable = targets[-1]
                hard_net = len(valid) + len(spillable) - self._hot_cost(tranche, valid + spillable)
                all_valid, _ = self._split_candidates(tranche)
                valid, spillable = self._take_pages(
                    tranche, all_valid, spillable, hard_net + batch_margin)
                # Growth may consume additional durable pages, but may not
                # extend the hard copy plan merely to fill its soft margin.
                # In particular, a small max_spill_pages must never turn an
                # optional reserve into repeated route-commit stalls.
                targets[-1] = (tranche, valid, spillable)
            if any(spillable for _, _, spillable in targets):
                for tranche, _, spillable in targets:
                    self._schedule_spills(tranche, spillable)
                return
            if any(len(valid) <= self._hot_cost(tranche, valid) for tranche, valid, _ in targets):
                self._settle_transition(detail="reclaim_candidates_changed")
                return
            for tranche, valid, _ in targets:
                reclaimed = self._release_valid(tranche, valid)
                if reclaimed <= 0:
                    raise RuntimeError("dynamic reclaim failed after validation; stop the worker group")
                self._transition["reclaimed"] += reclaimed
            self._settle_transition()

        def _reclaim_active_surplus(self, activated):
            """After a satisfied hard reclaim, reuse durable pages without new work."""
            self._require_drained()
            if (not extra_blocks or self.policy.pending is not None or self._pending_host_imports
                    or self._restore_reservations or self._restore_to_send or self._restore_started
                    or self._spill_releases or self._active_required_free
                    or self._deferred_required_free is not None or super().has_pending_work()):
                return
            remaining = extra_blocks
            tranches = self.policy.active_layers // self.policy.group_size
            for tranche in range(tranches):
                manager = self._resident[tranche][1]
                hot = self._hot[tranche][1]
                for rid, page in self._candidate_pages(tranche):
                    state = self.request_states.get(rid)
                    if ((tranche, rid) in activated or state is None
                            or page not in state.valid_pages or page in state.pending_pages
                            or self._host_page(rid, page) is None or not hot.has_hot(rid)):
                        continue
                    block = manager.get_resident_page(rid, page)
                    if block is None or block.ref_cnt != 1:
                        continue
                    if manager.release_resident_page(rid, page, expected_block=block) is not block:
                        raise RuntimeError("active surplus reclaim lost its resident page")
                    self.block_table_updates.add(rid)
                    self.active_reclaim_extra_released_blocks += 1
                    remaining -= 1
                    if not remaining:
                        return

        def set_sealed_wave_imports_ready(self, ready):
            """The runner owns this gate and revokes it before admitting another wave."""
            if type(ready) is not bool:
                raise ValueError("sealed wave imports readiness must be boolean")
            self._sealed_wave_imports_ready = (inflight_native or exact_hot_demand) and ready

        def _sealed_durable_pages(self, tranche):
            valid, _ = self._split_candidates(tranche, allow_spill=False)
            resident = self._resident[tranche][1]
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
            active = range(self.policy.active_layers // self.policy.group_size)
            block_size = self.resident_managers[0].block_size
            candidates = []
            for req in running:
                rid = req.request_id
                state = self.request_states.get(rid)
                warm_groups = sum(self._hot[i][1].has_hot(rid) for i in active)
                if state is None or not warm_groups:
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
                        candidates.append((rid, page, warm_groups))
            if not candidates:
                return
            ready = 0
            for tranche in active:
                hot = self._hot[tranche][1]
                for rid, page in self._sealed_durable_pages(tranche):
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
            LOG.info("%s", json.dumps(dict(event="vllm_hisparse_sealed_decode_backup",
                scheduler_step=scheduler_step, S=self.policy.active_layers, epoch=self.policy.epoch,
                crossing_required=required, free_blocks=free, ready_blocks=ready, pages=len(selected))))

        def _prewarm_sealed_decode(self):
            """Pay hot activation with backed pages to extend future in-flight reclaim."""
            start_ns = monotonic_ns()
            before = self._pool.get_num_free_blocks()
            activations = released = hot_blocks = eligible_added = 0
            for tranche in range(self.policy.active_layers // self.policy.group_size):
                hot = self._hot[tranche][1]
                by_request = {}
                for rid, page in self._sealed_durable_pages(tranche):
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
                    if self._release_valid(tranche, selected) != 1:
                        raise RuntimeError("sealed decode hot activation did not fund its reservation")
                    activations += 1
                    released += len(selected)
                    hot_blocks += cost
                    eligible_added -= remaining
                if activations == sealed_prewarm:
                    break
            LOG.info("%s", json.dumps(dict(
                event="vllm_hisparse_sealed_decode_prewarm", S=self.policy.active_layers,
                epoch=self.policy.epoch, activation_limit=sealed_prewarm, activations=activations,
                resident_pages_released=released, hot_blocks_allocated=hot_blocks,
                eligible_inflight_pages_added=eligible_added, free_before=before,
                free_after=self._pool.get_num_free_blocks(), elapsed_ns=monotonic_ns() - start_ns)))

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
            for tranche in range(self.policy.active_layers // self.policy.group_size):
                selected, _ = self._take_pages(
                    tranche, self._sealed_durable_pages(tranche), [],
                    sealed_margin - self._pool.get_num_free_blocks())
                self._release_valid(tranche, selected)
                if self._pool.get_num_free_blocks() >= sealed_margin:
                    break
            free = self._pool.get_num_free_blocks()
            LOG.info("%s", json.dumps(dict(
                event="vllm_hisparse_sealed_decode_headroom", S=self.policy.active_layers,
                epoch=self.policy.epoch, target_blocks=sealed_margin, free_before=before,
                free_after=free, net_blocks=free-before, start_ns=start_ns,
                elapsed_ns=monotonic_ns() - start_ns)))
            return True

        def _reclaim_active_inflight(self, shortage):
            if (not self._sealed_wave_imports_ready or self.needs_drain
                    or self._transition is not None or self._pending_host_imports
                    or self._restore_to_send or self._restore_started or self.spills_to_send
                    or super().has_pending_work()):
                return 0
            reclaimed = 0
            for tranche in range(self.policy.active_layers // self.policy.group_size):
                manager = self._resident[tranche][1]
                hot = self._hot[tranche][1]
                valid = []
                for rid, page in self._candidate_pages(tranche):
                    state = self.request_states.get(rid)
                    if (not hot.has_hot(rid) or state is None
                            or page not in state.valid_pages or page in state.pending_pages
                            or self._host_page(rid, page) is None):
                        continue
                    block = manager.get_resident_page(rid, page)
                    if (block is None or block.ref_cnt != 1
                            or block.block_id in self._shadow_gpu_to_host):
                        continue
                    valid.append((rid, page))
                selected, _ = self._take_pages(tranche, valid, [], shortage - reclaimed)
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
                    stats["max_queued_before_schedule"] = max(
                        stats["max_queued_before_schedule"], self._inflight_batches)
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
                # Scheduler pressure discovered after the low-watermark check
                # wins over a restore that has not left the control plane.
                self.abort_restore(detail="allocator_pressure_before_dispatch")
                if self._pool.get_num_free_blocks() - before >= num_blocks:
                    return self._pool.get_num_free_blocks() - before
            if self.policy.pending is not None or self._spill_releases:
                # A previous transfer can still be pending after the forward
                # queue drains. Preserve any larger allocator target instead
                # of making the scheduler rediscover it after the ACK.
                self._deferred_required_free = max(self._deferred_required_free or 0, required_free)
                return 0
            self._check_missing()
            active_tranches = range(self.policy.active_layers // self.policy.group_size)
            activated = set() if extra_blocks else None
            for tranche in active_tranches:
                valid, _ = self._split_candidates(tranche, allow_spill=False)
                remaining = required_free - self._pool.get_num_free_blocks()
                valid_now, _ = self._take_pages(tranche, valid, [], remaining + batch_margin)
                if activated is not None:
                    hot = self._hot[tranche][1]
                    activated.update((tranche, rid) for rid, _ in valid_now if not hot.has_hot(rid))
                self._release_valid(tranche, valid_now)
                if self._pool.get_num_free_blocks() >= required_free:
                    if activated is not None:
                        self._reclaim_active_surplus(activated)
                    return self._pool.get_num_free_blocks() - before
            for tranche in active_tranches:
                valid, spillable = self._split_candidates(tranche)
                remaining = required_free - self._pool.get_num_free_blocks()
                _, to_spill = self._take_pages(tranche, valid, spillable, remaining + batch_margin)
                if to_spill:
                    self._schedule_spills(tranche, to_spill)
                    if self._spill_releases:
                        self._active_required_free[tranche] = required_free
                        return self._pool.get_num_free_blocks() - before
            self.observe_pressure(required_free)
            return self._pool.get_num_free_blocks() - before

        def observe_pressure(self, required_blocks=0):
            free = self._pool.get_num_free_blocks()
            pending = bool(super().has_pending_work() or self._restore_reservations or self._pending_host_imports)
            reclaim, activation, peak, restore = ([0] * len(self._resident) for _ in range(4))
            if self.policy.pending is None and not pending:
                spare = free - required_blocks - self.policy.reserve_blocks
                active = self.policy.active_layers // self.policy.group_size
                if free < required_blocks:
                    self._check_missing()
                    for tranche in range(active, len(self._resident)):
                        valid, spillable = self._split_candidates(tranche)
                        valid, spillable = self._take_pages(
                            tranche, valid, spillable, len(valid) + len(spillable)
                        )
                        selected = valid + spillable
                        cost = self._hot_cost(tranche, selected)
                        reclaim[tranche] = len(selected)
                        activation[tranche] = cost
                        # The selected host copies are durable before their
                        # GPU pages are released to allocate hot blocks.
                        peak[tranche] = max(0, cost - len(selected))
                elif active and spare >= self.policy.low_watermark_blocks:
                    manager = self._resident[active - 1][1]
                    histories = manager.req_to_blocks.values()
                    if short_circuit_restore:
                        # Only an exact count at or below this limit may
                        # advance restore dwell. A larger count always resets it.
                        limit = spare - self.policy.low_watermark_blocks
                        restore[active - 1] = _count_restore_nulls(histories, limit)
                    else:
                        restore[active - 1] = sum(block.is_null for blocks in histories for block in blocks)
            proposal = self.policy.propose(Pressure(
                free, required_blocks, tuple(reclaim), tuple(restore),
                pending_transfer=pending,
                hot_activation_blocks_by_tranche=tuple(activation),
                hot_activation_peak_by_tranche=tuple(peak),
            ))
            if proposal.epoch is not None:
                self._transition = dict(proposal=proposal, **{"from": self.policy.active_layers},
                                        free=self._pool.get_num_free_blocks(), required=required_blocks,
                                        reclaimed=0, hot_released=0, spills=set(), restore=0,
                                        started_ns=monotonic_ns())
                self._log_transition("propose")
                if proposal.target > self.policy.active_layers:
                    self._growth_required_free = required_blocks
                    if not self._inflight_batches:
                        self._advance_growth()
                elif not self._inflight_batches:
                    self._check_restore_proposal()
                    self._begin_restore(proposal)
            return proposal

        def _check_restore_proposal(self):
            try:
                self._check_missing()
            except RuntimeError:
                self._settle_transition(detail="invalid_residency_before_restore")
                raise

        def update_spills(self, enqueued_counts, completed_counts):
            transforms = self._restore_reservations
            if any(pending.release_after for pending in self.pending_spills.values()):
                raise RuntimeError("native all-group release is unsupported by dynamic HiSparse")
            super().update_spills(
                {key: value for key, value in enqueued_counts.items() if key not in transforms},
                {key: value for key, value in completed_counts.items() if key not in transforms},
            )
            for transfer in list(self._spill_releases):
                if transfer in self.pending_spills:
                    continue
                for tranche, rid, page, state_id in self._spill_releases.pop(transfer):
                    state = self.request_states.get(rid)
                    if state is None or id(state) != state_id:
                        continue
                    if page not in state.valid_pages:
                        raise RuntimeError("native spill completed without publishing the host page")
            self.update_restores({key: value for key, value in completed_counts.items() if key in transforms},
                                 world_size=world_size)
            if not self._managed_barrier:
                self.process_transition_at_barrier()

        def _apply_verified_spill_releases(self):
            pending_tranches = {item[0] for pages in self._spill_releases.values() for item in pages}
            for tranche in list(self._active_required_free):
                if tranche in pending_tranches:
                    continue
                required_free = self._active_required_free.pop(tranche)
                remaining = required_free - self._pool.get_num_free_blocks()
                if remaining <= 0:
                    continue
                valid, _ = self._split_candidates(tranche, allow_spill=False)
                # The debt remains the hard target, not the optional margin.
                # If another event already paid the debt, the early continue
                # above avoids further work. Partial copies never publish early.
                selected, _ = self._take_pages(tranche, valid, [], remaining + batch_margin)
                self._release_valid(tranche, selected)

        def _begin_restore(self, proposal):
            self._require_drained()
            if self._pending_host_imports:
                self.abort_restore(detail="host_import_before_restore")
                return
            tranche = proposal.target // self.policy.group_size
            group, manager = self._resident[tranche]
            pages = []
            for rid, blocks in manager.req_to_blocks.items():
                state = self.request_states.get(rid)
                for page, block in enumerate(blocks):
                    if not block.is_null:
                        continue
                    source = self._host_page(rid, page)
                    if state is None or page not in state.valid_pages or source is None:
                        self._settle_transition(detail="missing_verified_host_backing")
                        raise RuntimeError("restore requires valid host backing for each missing page")
                    pages.append((rid, page, state, source))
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
            for (rid, page, state, (host_block, offset)), block in zip(pages, blocks, strict=True):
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
            native = super().build_offload_command()
            # A proposed route is not usable during spill preparation. The
            # worker may replay it only after publication of the corresponding
            # resident and hot block tables.
            command = DynamicCommand(native.page_transfers if native else [], self._restore_to_send,
                                     self.route_layers, self.policy.epoch)
            self._restore_to_send = ()
            return command

        def has_pending_work(self):
            return self.needs_drain or super().has_pending_work()

        def has_pending_reclamation(self):
            proposal = self.policy.pending
            return bool(self._drain_requested or self._spill_releases or self._active_required_free
                        or self._deferred_required_free is not None
                        or (proposal and proposal.target > self.policy.active_layers)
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
            if self._restore_reservations and all(
                self._restore_counts.get(transfer) == self._tp_size for transfer in self._restore_reservations
            ):
                self._finish_restore()

        def is_verified_restore_adoption(self, manager, request_id, page_idx, block):
            """Authorize only the exact page being published by the TP restore."""
            reservation = self._adopting_restore
            if reservation is None or self._inflight_batches:
                return False
            command = reservation.command
            return (
                request_id == command.request_id and page_idx == command.page_idx
                and manager is self.managers[command.group_index]
                and block is reservation.block
                and self.request_states.get(request_id) is reservation.request_state
                and self._restore_reservations.get(command.transfer_id) is reservation
                and self._restore_counts.get(command.transfer_id) == self._tp_size
            )

        def _finish_restore(self):
            self._require_drained()
            if self._pending_host_imports:
                self.abort_restore(detail="host_import_during_restore")
                return
            proposal = self.policy.pending
            tranche = proposal.target // self.policy.group_size
            manager = self._resident[tranche][1]
            hot = self._hot[tranche][1]
            adopt = []
            for reservation in self._restore_reservations.values():
                command = reservation.command
                if self.request_states.get(command.request_id) is reservation.request_state:
                    blocks = manager.req_to_blocks.get(command.request_id, ())
                    if command.page_idx >= len(blocks) or not blocks[command.page_idx].is_null:
                        raise RuntimeError("restore destination changed before publication")
                    adopt.append(reservation)
            expected = {(item.command.request_id, item.command.page_idx) for item in adopt}
            missing = {(rid, page) for rid, blocks in manager.req_to_blocks.items()
                       for page, block in enumerate(blocks) if block.is_null}
            if missing != expected:
                self.abort_restore(detail="cohort_changed_during_restore")
                # An admission can race a restore. The newly imported pages
                # remain on the old route and are candidates on the next retry.
                return
            for reservation in adopt:
                command = reservation.command
                self._adopting_restore = reservation
                try:
                    if not manager.adopt_resident_page(command.request_id, command.page_idx, reservation.block):
                        raise RuntimeError("verified restore could not be published; stop the worker group")
                finally:
                    self._adopting_restore = None
                self.block_table_updates.add(command.request_id)
            self._clear_restores({item.command.transfer_id for item in adopt})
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
            self._restore_to_send = ()
            self._restore_started = False

        def abort_restore(self, *, detail="worker_restore_aborted"):
            """Release reservations only after worker copies have been fenced."""
            self._require_drained()
            proposal = self.policy.pending
            if proposal is None or proposal.target >= self.policy.active_layers:
                raise RuntimeError("no restore is pending")
            self._clear_restores(set())
            self._settle_transition(detail=detail)

    return DynamicCoordinator
