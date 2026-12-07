"""Steady decode window observer for MiniMax native SGLang PD; no per-step device reads."""

import hashlib
import json
import os
import time

from benchmarks import minimax_sgl_selection as selection

WARM = 32
DECODE_OUTPUT = max(selection.STEPS) if selection.enabled() else 512
OUTPUT = DECODE_OUTPUT + 1  # SGLang counts the restored P boundary in output_ids.
PLACEMENT_ENV = "MM_STEADY_RESIDENCY"
TIMING_END_BOUNDARY = "pre_forward_lookahead"


def validate_window(warm, steps):
    """Keep one guaranteed real forward after the measured interval.

    The end event is recorded before that forward, exactly as in historical
    D33--D288 measurements. Short windows are explicit, not evidence of stability.
    """
    if (type(warm) is not int or type(steps) is not int
            or warm < 1 or steps < 1 or warm + steps >= DECODE_OUTPUT):
        raise ValueError("invalid matched decode window: require warm>=1, steps>=1 and a real lookahead step")


class ResidencyObserver:
    """Compress committed CPU layer modes at verified Graph boundaries."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.import_state = self._state(0, self.sample())
        self.complete_through = 0
        self.last = None
        self.first_decode = None
        self.committed = []
        self.fill_changes = []

    def sample(self):
        rt = self.runtime
        return tuple(rt.kv.mode), rt.level, rt.fill_job is not None

    def _state(self, ordinal, sample):
        modes, level, filling = sample
        from runtime.elastic_kv import OFFLOADED, RESIDENT

        if not modes or any(mode not in (OFFLOADED, RESIDENT) for mode in modes):
            raise ValueError("invalid committed residency mode")
        layers = self.runtime.kv.layers
        if len(layers) != len(modes):
            raise ValueError("wrong committed residency geometry")
        offloaded = [layer for layer, mode in zip(layers, modes) if mode == OFFLOADED]
        return dict(ordinal=ordinal, level=level, fill_pending=filling, offloaded_layers=offloaded,
                    offloaded_units=len(offloaded), total_units=len(modes))

    def accept(self, ordinal, sample):
        if ordinal != self.complete_through + 1 or ordinal > DECODE_OUTPUT:
            raise ValueError("noncontiguous verified residency Graph")
        if self.last is None:
            self.first_decode = self._state(ordinal, sample)
        else:
            if sample[:2] != self.last[:2]:
                self.committed.append(self._state(ordinal, sample))
            if sample[2] != self.last[2]:
                self.fill_changes.append(dict(ordinal=ordinal, fill_pending=sample[2]))
        self.last = sample
        self.complete_through = ordinal

    def report(self, batch):
        if self.complete_through != DECODE_OUTPUT:
            raise ValueError("incomplete verified residency Graph trace")
        return dict(
            import_state=self.import_state,
            decode_steps=self.complete_through,
            actual_batch=batch,
            full_graph_ordinals=list(range(1, self.complete_through + 1)),
            transition_trace=dict(first_decode=self.first_decode, committed=self.committed,
                                  complete_through=self.complete_through),
            fill_changes=self.fill_changes,
        )


class Window:
    def __init__(self, rids, rank, steps, events, stream, clock=time.perf_counter_ns, *, warm=WARM):
        validate_window(warm, steps)
        if (
            len(set(rids)) != len(rids)
            or not rids
        ):
            raise ValueError("invalid matched decode window")
        self.rids, self.rank, self.steps = tuple(rids), rank, steps
        self.warm = warm
        self.start, self.end = events
        self.stream, self.clock = stream, clock
        self.launched = self.policies = self.returned = 0
        self.current = None
        self.seen_replay = False
        self.start_ns = self.end_ns = None

    def policy(self, batch, disabled):
        if batch is None or not batch.forward_mode.is_decode():
            return
        actual = tuple(q.rid for q in batch.reqs)
        if disabled or actual != self.rids:
            raise ValueError(
                "native scheduler serialized or changed the wave: "
                + json.dumps(dict(rank=self.rank, policy_ordinal=self.policies + 1,
                                  overlap_disabled=bool(disabled),
                                  expected_rids=self.rids, actual_rids=actual))
            )
        self.policies += 1

    def enter(self, batch):
        if (
            self.current is not None
            or self.launched + 1 != self.policies
            or batch.batch_size != len(self.rids)
            or tuple(batch.rids or ()) != self.rids
        ):
            raise ValueError("raw decode batch differs from native overlap decision")
        self.current, self.seen_replay = batch, False
        self.launched += 1
        if self.launched == self.warm + 1:
            self.start.record(self.stream)
            self.start_ns = self.clock()
        elif self.launched == self.warm + 1 + self.steps:
            self.end.record(self.stream)
            self.end_ns = self.clock()

    def replay(self, shape, batch):
        if (
            batch is not self.current
            or self.seen_replay
            or int(shape.size) != len(self.rids)
        ):
            raise ValueError("graph dispatch differs from the unpadded wave")
        self.seen_replay = True

    def leave(self, result):
        if not self.seen_replay or not result.can_run_graph:
            raise ValueError("decode did not return from its full CUDA graph")
        self.returned += 1
        self.current = None

    def report(self, requests):
        if (
            self.start_ns is None
            or self.end_ns is None
            or self.start_ns >= self.end_ns
            or self.policies != self.launched
            or self.launched != self.returned
            or self.returned not in (OUTPUT - 1, OUTPUT)
        ):
            raise ValueError("incomplete pure-decode capture")
        self.end.synchronize()
        ms = self.start.elapsed_time(self.end)
        if not 0 < ms < float("inf"):
            raise ValueError("invalid CUDA clock")
        outputs = []
        for rid in self.rids:
            ids = list(requests[rid].output_ids)
            if len(ids) != OUTPUT:
                raise ValueError("incomplete request at native completion")
            outputs.append(
                {
                    "rid": rid,
                    "first": ids[0],
                    "count": len(ids),
                    "decode_count": len(ids) - 1,
                    "sha256": hashlib.sha256(
                        json.dumps(ids[1:], separators=(",", ":")).encode()
                    ).hexdigest(),
                }
            )
        return {
            "rank": self.rank,
            "native_overlap": True,
            "real_B": len(self.rids),
            "returned_graphs": self.returned,
            "start_ordinal": self.warm + 1,
            "stop_ordinal_exclusive": self.warm + 1 + self.steps,
            "timing_end_boundary": TIMING_END_BOUNDARY,
            "host_start_ns": self.start_ns,
            "host_stop_ns": self.end_ns,
            "cuda_elapsed_ms": ms,
            "host_elapsed_ms": (self.end_ns - self.start_ns) / 1e6,
            "outputs": outputs,
        }


def pool_capacity(scheduler, elastic=None):
    allocator = scheduler.token_to_kv_pool_allocator
    pool = allocator.get_kvcache()
    main = pool.main_pool

    def bytes_of(sub):
        if sub is None:
            return 0
        return sum(t.nbytes for t in (*sub.k_buffer, *getattr(sub, "v_buffer", ())))

    def row_bytes(sub):
        return sum(t[0].nbytes for t in (*sub.k_buffer, *getattr(sub, "v_buffer", ())))

    physical_rows = int(pool.size)
    logical_rows = int(pool.index_k_pool.size)
    host = (
        scheduler.hisparse_coordinator.mem_pool_host
        if scheduler.enable_hisparse
        else None
    )
    index_bytes = bytes_of(pool.index_k_pool) + bytes_of(pool.index_kv_pool)
    index_virtual_bytes = index_bytes
    shared_free = 0
    scope = "separate_main_and_index"
    if elastic is None:
        main_bytes = bytes_of(main)
        mapped = main_bytes
        hot, logical = physical_rows, logical_rows
        level = None
    else:
        rt = elastic["runtime"]
        main_bytes = len(rt.memory.handles) * rt.memory.layout.chunk
        mapped = rt.memory.used_chunks * rt.memory.layout.chunk
        hot, logical = rt.hot.tokens(), rt.logical.tokens()
        level = rt.level
        if elastic.get("index_stock_bytes", 0):
            from runtime.elastic_memory import ALWAYS, SWITCHABLE
            memory = rt.memory
            roles = {ALWAYS: 0, SWITCHABLE: 0}
            for buf in memory.buffers.values():
                if buf.spec.kind not in roles:
                    raise ValueError("unexpected buffer role in MiniMax joint capacity receipt")
                roles[buf.spec.kind] += sum(h is not None for h in buf.chunks) * memory.layout.chunk
            index_bytes = roles[ALWAYS]
            main_bytes = mapped = roles[SWITCHABLE]
            shared_free = memory.free_chunks * memory.layout.chunk
            if main_bytes + index_bytes + shared_free != len(memory.handles) * memory.layout.chunk:
                raise ValueError("joint MiniMax physical capacity accounting disagrees")
            scope = "joint_main_and_index_vmm"
    return {
        "page_size": int(pool.page_size),
        "profiled_physical_main_rows": physical_rows,
        "main_physical_bytes": main_bytes,
        "main_mapped_bytes": mapped,
        "logical_capacity_rows": logical_rows,
        "logical_main_payload_bytes": logical_rows * row_bytes(main),
        "active_hot_rows": hot,
        "active_logical_rows": logical,
        "active_level": level,
        "index_device_bytes": index_bytes,
        "index_virtual_capacity_bytes": index_virtual_bytes,
        "physical_pool_scope": scope,
        "shared_unmapped_physical_bytes": shared_free,
        "device_main_and_index_bytes": main_bytes + index_bytes + shared_free,
        "host_capacity_rows": int(host.size) if host else 0,
        "host_main_bytes": host.k_buffer.nbytes + host.v_buffer.nbytes if host else 0,
        "effective_host_ratio": logical_rows // physical_rows if host else None,
    }


def resident_import_proof(kv, requests):
    """Sample both ends of each request and a page crossing in every resident K/V layer."""
    from runtime.elastic_kv import RESIDENT
    t = kv.torch
    slots, positions = [], []
    for req in requests:
        n = len(req.origin_input_ids)
        offsets = sorted({0, min(127, n - 1), min(128, n - 1), n - 1})
        slots.extend([req.kv.req_pool_idx] * len(offsets))
        positions.extend(offsets)
    slots = t.tensor(slots, dtype=t.long, device=kv.device)
    positions = t.tensor(positions, dtype=t.long, device=kv.device)
    logical = kv.c.req_to_token_pool.req_to_token[slots, positions].long()
    host = kv.c.req_to_host_pool[slots, positions].long().cpu()
    if int(host.min()) < 0 or int(logical.min()) <= 0:
        raise ValueError("unallocated resident import row")
    layers = []
    for i, mode in enumerate(kv.mode):
        if mode != RESIDENT:
            continue
        dst = logical + kv.hot_offset[i]
        for gpu, cpu in ((kv.rows.k[i], kv.rows.host.k_buffer[i]),
                         (kv.rows.v[i], kv.rows.host.v_buffer[i])):
            actual = gpu[dst].contiguous().view(t.uint8).cpu()
            expected = cpu[host].contiguous().view(t.uint8)
            if not t.equal(actual, expected):
                raise ValueError(f"resident import byte mismatch in layer {kv.layers[i]}")
        layers.append(kv.layers[i])
    return {"layers": layers, "positions_per_layer": len(positions), "requests": len(requests)}


def install(scheduler, cohort, dest, model, backend, parallel):
    import torch

    steps = int(os.environ["MM_STEADY_STEPS"])
    warm = int(os.environ.get("MM_STEADY_WARM_STEPS", WARM))
    validate_window(warm, steps)
    rank = parallel.tp_rank
    capture = None
    profile_range = os.environ.get("HISPARSE_PD_NSYS_RANGE")
    if profile_range is not None:
        from benchmarks.pd_nsight_window import CaptureWindow

        capture = CaptureWindow.from_env(rank)
        if capture is None or capture.last + 1 > DECODE_OUTPUT:
            raise ValueError(
                "Nsight range requires one following guaranteed real D step"
            )
    elastic = None
    if os.environ.get("MM_STEADY_ARM") in ("D", "E"):
        from runtime.elastic_device import _state

        elastic = _state()
    placement = None
    if os.environ.get(PLACEMENT_ENV) == "1":
        if elastic is None:
            raise ValueError(f"{PLACEMENT_ENV}=1 requires a MiniMax D/E worker")
        placement = ResidencyObserver(elastic["runtime"])
    at_release = pool_capacity(scheduler, elastic)
    expected_tp = int(os.environ.get("MM_STEADY_TP", "8"))
    if (
        expected_tp not in (4, 8)
        or parallel.tp_size != expected_tp
        or not cohort
        or torch.cuda.current_device() != scheduler.forward_stream.device.index
    ):
        raise ValueError("expected the configured TP4/TP8 CUDA worker with a local forward stream")
    window = Window(
        cohort,
        rank,
        steps,
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)),
        scheduler.forward_stream,
        warm=warm,
    )
    # Prime lazy CUDA event allocations before any wave decode.
    window.start.record(window.stream)
    window.end.record(window.stream)
    native_policy, native_idle = (
        scheduler.is_disable_overlap_for_batch,
        scheduler.on_idle,
    )
    native_forward, native_replay = model.ModelRunner.forward, backend.replay
    requests = {}
    reported = False
    resident_proof = None

    def policy(batch, *args, **kwargs):
        nonlocal resident_proof
        disabled = native_policy(batch, *args, **kwargs)
        if reported:
            return disabled
        window.policy(batch, disabled)
        if window.policies == 1 and not requests:
            requests.update((q.rid, q) for q in batch.reqs)
            if elastic is not None:
                kv = elastic['runtime'].kv
                resident_proof = resident_import_proof(kv, batch.reqs)
                if os.environ.get('MM_TP8_NATIVE_SHA'):
                    from benchmarks.minimax_native_tp8_capsule import verify_resident_history
                    resident_proof['tp8_full_readback'] = verify_resident_history(kv, batch.reqs)
        return disabled

    def replay(self, shape_key, static_forward_batch, **kwargs):
        result = native_replay(self, shape_key, static_forward_batch, **kwargs)
        if window.current is not None:
            window.replay(shape_key, static_forward_batch)
        return result

    def forward(self, forward_batch, *args, **kwargs):
        if reported or not forward_batch.forward_mode.is_decode():
            return native_forward(self, forward_batch, *args, **kwargs)
        if (
            window.launched in (warm, warm + steps)
            and torch.cuda.current_stream() != window.stream
        ):
            raise ValueError("timing event does not share the actual forward stream")
        window.enter(forward_batch)
        sample = (placement.sample() if placement is not None and window.launched <= DECODE_OUTPUT else None)
        if capture is None:
            result = native_forward(self, forward_batch, *args, **kwargs)
        else:
            with capture.step(window.launched, forward_batch.batch_size):
                result = native_forward(self, forward_batch, *args, **kwargs)
        window.leave(result)
        if selection.enabled() and window.returned in selection.STEPS:
            selection.export(dest, rank, window.returned, forward_batch, requests)
        if sample is not None:
            placement.accept(window.returned, sample)
        if os.environ.get("MM_SGL_MISS_AUDIT") == "1":
            selected_steps = {1, 33, 64, 95, 96, 97, 127, 128, 129, 160, 192, 224, 256, 288, 384, 512}
            if window.returned in selected_steps:
                if elastic is None:
                    raise ValueError("MiniMax miss audit currently requires an elastic D/E worker")
                from runtime.elastic_kv import OFFLOADED
                snapshots = elastic.get("miss_audit_snapshots", {})
                snapshot = snapshots.get(forward_batch.batch_size)
                offloaded = [layer for layer in elastic['eligible']
                             if elastic['runtime'].layer_mode(layer) == OFFLOADED]
                if snapshot is None:
                    if offloaded:
                        raise ValueError("offloaded decoder has no pre-swap Graph snapshot")
                else:
                    private = dest / 'private-miss-prestate'
                    private.mkdir(exist_ok=True)
                    info = snapshot.read(ordinal=window.returned, rank=rank,
                                         num_real_reqs=forward_batch.batch_size,
                                         offloaded_layers=offloaded,
                                         private_npz=private / f'rank-{rank}-d-{window.returned}.npz')
                    with (dest / f'miss-rank-{rank}-d-{window.returned}.json').open('x') as handle:
                        json.dump(info, handle)
        return result

    def idle(*args, **kwargs):
        nonlocal reported
        if (
            not reported
            and window.returned >= OUTPUT - 1
            and requests
            and all(q.finished() for q in requests.values())
        ):
            info = window.report(requests)
            info.update(
                resident_import_proof=resident_proof,
                capacity_at_release=at_release,
                capacity_at_end=pool_capacity(scheduler, elastic),
                profile_range=profile_range,
            )
            if placement is not None:
                info.update(placement.report(len(cohort)))
            info["gpu_uuid"] = (
                str(torch.cuda.get_device_properties(window.stream.device).uuid)
                .lower()
                .removeprefix("gpu-")
            )
            path = dest / f"steady-rank-{rank}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(info))
            os.replace(temp, path)
            reported = True
        return native_idle(*args, **kwargs)

    scheduler.is_disable_overlap_for_batch, scheduler.on_idle = policy, idle
    backend.replay, model.ModelRunner.forward = replay, forward
