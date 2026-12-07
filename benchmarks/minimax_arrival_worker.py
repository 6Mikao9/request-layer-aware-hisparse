"""Opt-in worker bindings for the private MiniMax TP8 open-loop experiment."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time


VARIANT = "b8-overlap-tp8-arrival"
CONFIG_ENV = "MM_ARRIVAL_CONFIG"
CONFIG_SHA_ENV = "MM_ARRIVAL_CONFIG_SHA"
SCHEDULER = "sglang.srt.managers.scheduler"
_CONFIG = None
TEMPLATE_SHA = {
    "file_handoff.py": "b56427a515b3d792a92fb51f992359483bd64121ff7cc0be1f0fd711525b0e96",
    "import_wave.py": "971728a0a444888b4e3f3989c63eccbd3e7e2112e7acfaf18a8cd2134b944444",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path, sha):
    raw = Path(path).read_bytes()
    if digest(raw) != sha:
        raise ValueError("arrival artifact SHA256 mismatch")
    return raw


def artifact(ref):
    return json.loads(read_pinned(ref["path"], ref["sha256"]))


def load_config(path, sha):
    from benchmarks.minimax_arrival_manifest import SCHEMA, _sources

    config = json.loads(read_pinned(path, sha))
    if config["schema"] != "minimax-arrival-worker-v1":
        raise ValueError("unknown arrival worker schema")
    if type(config.get("async_cpu_main", False)) is not bool:
        raise ValueError("async_cpu_main must be boolean")
    wave = artifact(config["wave"])
    qualification = artifact(config["qualification_plan"])
    plans = [qualification] + [artifact(ref) for ref in config["plan_paths"]]
    capsule = json.loads(read_pinned(Path(config["capsule_root"]) / "manifest.json",
                                    qualification["capsule_sha256"]))
    sources = _sources(wave, capsule)
    wave_sha = digest(json.dumps([(e["sha"], e["input_sha"]) for e in wave]).encode())
    if capsule["schema"] != "minimax-native-tp8-v1" or capsule["identity"] != wave_sha:
        raise ValueError("arrival worker does not match the native TP8 capsule")
    if (len(plans) < 2 or len(qualification["sources"]) != 16
            or qualification["sources"] != sources[:16]):
        raise ValueError("expected one 16-source qualification plan and measured plans")
    arrivals, runs = {}, set()
    for plan in plans:
        if (plan["schema"] != SCHEMA or plan["tp_size"] != 8 or plan["wave_identity"] != wave_sha
                or plan["run_id"] in runs or any(plan[key] != qualification[key] for key in (
                    "capsule_sha256", "source_bank_sha256", "sources"))):
            raise ValueError("arrival plans have incompatible provenance")
        runs.add(plan["run_id"])
        for arrival in plan["arrivals"]:
            rid = arrival["transport_rid"]
            if rid in arrivals or rid in capsule["requests"]:
                raise ValueError("duplicate or source/live aliased transport RID")
            arrivals[rid] = (arrival["source_rid"], plan is qualification)
    if sorted(a["source_rid"] for a in qualification["arrivals"]) != sorted(
            s["source_rid"] for s in qualification["sources"]):
        raise ValueError("qualification must import each source exactly once")
    config.update(cache_plan=qualification | {"arrivals": [
        a for plan in plans for a in plan["arrivals"]
    ]}, source_entries={e["rid"]: e for e in wave}, transport=arrivals)
    payload = qualification["resources"]["source_bank_bytes_per_rank"]
    config["stage_peaks"] = [
        payload + 3 * 128 * 2 * max(
            count for source in qualification["sources"]
            for _, count, _ in capsule["requests"][source["source_rid"]]["ranks"][rank])
        for rank in range(8)
    ]
    model_hashes = set()
    for source in qualification["sources"]:
        e = config["source_entries"][source["source_rid"]]
        selector = json.loads(read_pinned(e["manifest"], e["sha"]))
        # The selector can come from the older TP4 prefill. The native TP8
        # boundary is verified separately against the capsule by _sources.
        if selector["prompt_tokens"] != e["length"] or selector["input_sha256"] != e["input_sha"]:
            raise ValueError("sealed selector manifest identity differs")
        model_hashes.add(selector["model_config_sha256"])
    if len(model_hashes) != 1:
        raise ValueError("the source bank does not share a receiver model config")
    config["model_sha256"], = model_hashes
    return config


def config():
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config(os.environ[CONFIG_ENV], os.environ[CONFIG_SHA_ENV])
    return _CONFIG


def entry(rid):
    frozen = config()
    source, qualification = frozen["transport"][rid]
    return frozen["source_entries"][source] | {
        "rid": rid, "source_rid": source, "qualification": qualification,
    }


def agree(group, local, *, dist):
    if dist.get_world_size(group) != 8:
        raise RuntimeError("arrival requires TP8 CPU votes")
    votes = [None] * 8
    dist.all_gather_object(votes, local, group=group)
    if any(vote != local for vote in votes) or local[0] is not True:
        raise RuntimeError("arrival operation did not agree across the eight ranks")


def _staging_vote(group, rank, local, *, dist):
    votes = [None] * 8
    dist.all_gather_object(votes, {"rank": rank, **local}, group=group)
    if sorted(vote["rank"] for vote in votes) != list(range(8)):
        raise RuntimeError("incomplete arrival staging rank votes")
    return votes


def _write_stage(cfg, rank, stage, record):
    path = Path(cfg["events_dir"]) / f"arrival-stage-{stage}-rank-{rank}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle)


def stage_cache(cfg, rank, group, *, dist, snapshot, load):
    """Coordinate host-only pre/post staging evidence before the serving loop."""
    from collections import Counter
    from benchmarks.minimax_host_headroom import RankHostPeak, cgroup_headroom, evaluate_headroom

    if dist.get_world_size(group) != 8:
        raise RuntimeError("arrival staging requires eight CPU group ranks")
    if dist.get_backend(group) != "gloo":
        raise RuntimeError("arrival staging requires a Gloo CPU group")
    reserve = cfg.get("staging_runtime_reserve_bytes_per_rank", 4 * 1024**3)
    payload = cfg["cache_plan"]["resources"]["source_bank_bytes_per_rank"]
    peak = cfg["stage_peaks"][rank]

    def receipt():
        record = dict(snapshot=None, error=None)
        try:
            record["snapshot"] = snapshot()
        except Exception as error:
            record["error"] = type(error).__name__
            record["error_detail"] = str(error)[:400]
        return record

    dist.barrier(group=group)
    local = receipt()
    _write_stage(cfg, rank, "before", local)
    before = _staging_vote(group, rank, local, dist=dist)
    check = dict(fits=False)
    if any(row["error"] for row in before):
        check["reason"] = "missing_worker_memory_snapshot"
    elif (type(reserve) is not int or reserve < 0
          or any(need < payload or need > cfg["max_staging_bytes"] for need in cfg["stage_peaks"])):
        check["reason"] = "invalid_declared_source_staging_budget"
    else:
        reports = [row["snapshot"] for row in before]
        count = Counter(report["numa_node"] for report in reports)
        if sorted(count.values()) != [4, 4]:
            check.update(reason="expected_four_ranks_on_each_of_two_numa_nodes", ranks_by_node=dict(count))
        else:
            demands = [
                RankHostPeak(row["snapshot"]["numa_node"], payload, 0,
                             cfg["stage_peaks"][row["rank"]] - payload, reserve, reserve)
                for row in before
            ]
            node_limits = {
                node: min(row["node_budget"]["headroom_bytes"] for row in reports if row["numa_node"] == node)
                for node in count
            }
            cg_limits = [cgroup_headroom(row["host"]["visible_cgroup_v2"]) for row in reports]
            check = evaluate_headroom(
                demands, node_headroom_bytes=node_limits,
                global_available_bytes=min(row["host"]["MemAvailable_bytes"] for row in reports),
                cgroup_headroom_bytes=min((limit for limit in cg_limits if limit is not None), default=None),
            )
    check.update(source_payload_bytes_per_rank=payload, source_peak_bytes_by_rank=cfg["stage_peaks"],
                 staging_runtime_reserve_bytes_per_rank=reserve)
    _write_stage(cfg, rank, "vote", check)
    if not check["fits"]:
        raise RuntimeError("arrival source staging cannot be admitted on all eight ranks")

    cache = None
    loaded_error = None
    try:
        cache = load()
        if cache.peak_payload_bytes != peak or cache.payload_bytes != payload:
            raise ValueError("staged cache disagrees with admitted payload")
    except Exception as error:
        loaded_error = type(error).__name__
    dist.barrier(group=group)
    local = receipt()
    local["load_error"] = loaded_error
    _write_stage(cfg, rank, "after", local)
    after = _staging_vote(group, rank, local, dist=dist)
    if any(row["error"] or row["load_error"] for row in after):
        raise RuntimeError("arrival source staging failed on at least one rank")
    return cache


def require_overlap_loop(scheduler):
    if (not scheduler.enable_overlap
            or scheduler.schedule_stream.cuda_stream == scheduler.forward_stream.cuda_stream):
        raise RuntimeError("arrival requires distinct native schedule and forward streams")
    loop = inspect.unwrap(scheduler.event_loop_overlap_disagg_decode.__func__).__code__
    frame = inspect.currentframe().f_back
    try:
        while frame is not None:
            if frame.f_code == loop and frame.f_locals.get("self") is scheduler:
                return
            frame = frame.f_back
    finally:
        del frame
    raise RuntimeError("arrival is outside the pinned native PD overlap loop")


def runtime_for(scheduler):
    if scheduler.enable_hisparse:
        from runtime.elastic_device import _runtime
        return _runtime()
    return None


def register_variant():
    from runtime import elastic_device, minimax_index_vmm

    original = elastic_device._FILE_RECEIVERS["b8-overlap-tp8"]
    pins = original | TEMPLATE_SHA
    old = elastic_device._FILE_RECEIVERS.setdefault(VARIANT, pins)
    if old != pins:
        raise ValueError("conflicting arrival receiver variant")
    if VARIANT not in minimax_index_vmm.FILE_HANDOFFS:
        minimax_index_vmm.FILE_HANDOFFS += (VARIANT,)
    return pins


def prepare_overlay(disaggregation_dir):
    """Replace only the two helpers after checking the TP8 executable pins.

    Existing helper hashes differ on the resident arm, so this consumes a
    prepared native overlap overlay prior to role-specific helper substitution.
    """
    from runtime import elastic_device

    directory = Path(disaggregation_dir)
    native = elastic_device._FILE_RECEIVERS["b8-overlap-tp8"]
    payload = {}
    for name in ("decode.py", "import_replay.py"):
        read_pinned(directory / name, native[name])
    for name, sha in TEMPLATE_SHA.items():
        raw = Path(__file__).with_name("minimax_arrival_" + name).read_bytes().replace(b"\r\n", b"\n")
        if digest(raw) != sha:
            raise ValueError("unexpected arrival helper template hash")
        payload[name] = raw
    for name, raw in payload.items():
        temp = directory / (name + ".arrival-new")
        with temp.open("xb") as handle:
            handle.write(raw)
        os.replace(temp, directory / name)
    return native | TEMPLATE_SHA


class Worker:
    def __init__(self, scheduler, cfg, cache):
        self.scheduler, self.cfg, self.cache = scheduler, cfg, cache
        self.rank = scheduler.disagg_decode_transfer_queue.tp_rank
        self.committed = set()
        self.released = set()
        self.verified = set()
        self.qualification_rids = {rid for rid, (_, is_qualification) in cfg["transport"].items()
                                   if is_qualification}
        self.qualified = False
        self.path = Path(cfg["events_dir"]) / f"arrival-rank-{self.rank}.jsonl"
        self.handle = self.path.open("x", encoding="utf-8")
        self.next_sample = 0
        self.decode = {}
        self.last_mode = None
        self.last_copy_stats = None
        self.current_b = None
        self.bucket = None
        self.loop_verified = False
        self.emit("staged", payload_bytes=cache.payload_bytes, peak_payload_bytes=cache.peak_payload_bytes)

    def emit(self, event, **fields):
        self.handle.write(json.dumps(dict(event=event, rank=self.rank, time_ns=time.perf_counter_ns(), **fields)) + "\n")
        self.handle.flush()

    def sample(self, runtime):
        now = time.perf_counter_ns()
        if now < self.next_sample:
            return
        self.next_sample = now + 200_000_000
        s = self.scheduler
        copy_stats = getattr(self.cache, "cpu_main_copy_stats", None)
        if copy_stats is not None and copy_stats != self.last_copy_stats:
            self.emit("cpu_main_copy_counters", **copy_stats)
            self.last_copy_stats = dict(copy_stats)
        running = getattr(s.running_batch, "reqs", ())
        held = runtime.kv.fills if runtime is not None else ()
        mode = (tuple(runtime.kv.mode) if runtime is not None else ())
        if (not self.qualified and len(self.verified) == len(self.cfg["cache_plan"]["sources"])
                and self.qualification_rids <= self.released
                and all(not self.cfg["transport"][q.rid][1] for _, q in held)):
            self.cache.allow_nonreadback()
            self.qualified = True
            self.emit("qualified", sources=len(self.verified))
        if mode != self.last_mode:
            self.emit("layer_state", layers=list(mode))
            self.last_mode = mode
        if self.rank == 0:
            preallocation = s.disagg_decode_prealloc_queue
            parts = {
                "waiting": s.waiting_queue, "preallocation": preallocation.queue,
                "retracted": preallocation.retracted_queue,
                "transfer": s.disagg_decode_transfer_queue.queue,
                "held_fill": [q for _, q in held],
            }
            def rids(rows):
                return {getattr(getattr(q, "req", q), "rid", None) for q in rows} - {None}
            active = rids(running)
            queued = {name: rids(rows) - active for name, rows in parts.items()}
            from runtime.elastic_kv import OFFLOADED
            self.emit("sample", active=len(active), server_queued=len(set().union(*queued.values())),
                      queue_components={k: len(v) for k,v in queued.items()},
                      level=getattr(runtime, "level", None) if runtime is not None else 0,
                      offloaded_layers=sum(m == OFFLOADED for m in mode))
        if self.decode:
            self.emit("decode_histogram", rows=[[*key, n] for key, n in self.decode.items()])
            self.decode.clear()


def install_scheduler(cls):
    if getattr(cls, "_minimax_arrival_scheduler", False):
        return
    native = cls.__init__

    def init(self, *args, **kwargs):
        from sglang.srt.disaggregation import decode

        directory = Path(decode.__file__).resolve().parent
        for name, sha in register_variant().items():
            read_pinned(directory / name, sha)
        native(self, *args, **kwargs)
        from benchmarks.minimax_arrival_cache import ArrivalCache
        from benchmarks.minimax_host_headroom import staging_snapshot
        from sglang.srt.runtime_context import get_device
        import torch.distributed as dist
        cfg = config()
        queue = self.disagg_decode_transfer_queue
        if not self.enable_overlap or not 0 <= queue.tp_rank < 8:
            raise ValueError("arrival requires native TP8 PD overlap")
        read_pinned(Path(self.model_config.model_path) / "config.json", cfg["model_sha256"])
        cache = stage_cache(
            cfg, queue.tp_rank, queue.gloo_group, dist=dist,
            snapshot=lambda: staging_snapshot(gpu_id=get_device().gpu_id),
            load=lambda: ArrivalCache.load(
                cfg["capsule_root"], cfg["cache_plan"], queue.tp_rank,
                artifact(cfg["inputs"]), max_bytes=cfg["max_staging_bytes"], pin_memory=cfg["pin_staging"],
                cpu_contiguous_copy=cfg.get("cpu_contiguous_copy", False),
                cpu_main_copy_max_runs=cfg.get("cpu_main_copy_max_runs", 0)),
        )
        self._minimax_arrival = Worker(self, cfg, cache)
        if cfg.get("async_cpu_main", False):
            from benchmarks.minimax_arrival_async_cpu import install as install_cpu_imports
            install_cpu_imports(queue, self._minimax_arrival)
        install_observer(self, self._minimax_arrival)

    cls.__init__ = init
    cls._minimax_arrival_scheduler = True


def install_observer(scheduler, worker):
    from sglang.srt.disaggregation import import_replay
    from sglang.srt.model_executor import model_runner as model
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    root = Path(model.__file__).resolve().parent
    for name, sha in dict(import_replay.PINS, **{
        "model_runner.py": "c3e8e4cab00b8d6a4303c8332ff5e2fea4618c57000aa2c9b4b78b42eeaab6a7",
    }).items():
        read_pinned(root / name, sha)
    forward, replay = model.ModelRunner.forward, FullCudaGraphBackend.replay
    native_ingest = scheduler.ingest_requests
    native_process = scheduler.process_input_requests
    native_policy = scheduler.is_disable_overlap_for_batch
    overlap_disabled = None

    def observed_replay(self, shape_key, static_forward_batch, **kwargs):
        result = replay(self, shape_key, static_forward_batch, **kwargs)
        if worker.current_b is not None:
            if worker.bucket is not None or int(shape_key.size) < worker.current_b:
                raise RuntimeError("unexpected arrival Graph replay bucket")
            worker.bucket = int(shape_key.size)
        return result

    def observed_forward(self, forward_batch, *args, **kwargs):
        if not forward_batch.forward_mode.is_decode():
            return forward(self, forward_batch, *args, **kwargs)
        worker.current_b, worker.bucket = int(forward_batch.batch_size), None
        try:
            result = forward(self, forward_batch, *args, **kwargs)
            graph = bool(result.can_run_graph)
            if graph != (worker.bucket is not None):
                raise RuntimeError("arrival full Graph replay differs from runner result")
            if overlap_disabled is None:
                raise RuntimeError("decode lacks a native overlap policy decision")
            key = (worker.current_b, worker.bucket, graph, overlap_disabled)
            worker.decode[key] = worker.decode.get(key, 0) + 1
            return result
        finally:
            worker.current_b = worker.bucket = None

    def observed_process(recv_reqs):
        if worker.rank == 0:
            for obj in recv_reqs:
                for request in scheduler._tokenized_requests(obj):
                    if request.rid in worker.cfg["transport"]:
                        worker.emit("received", rid=request.rid)
        return native_process(recv_reqs)

    def observed_ingest(*args, **kwargs):
        rows = native_ingest(*args, **kwargs)
        worker.sample(runtime_for(scheduler))
        return rows

    def observed_policy(batch, *args, **kwargs):
        nonlocal overlap_disabled
        disabled = native_policy(batch, *args, **kwargs)
        overlap_disabled = bool(disabled) if batch is not None and batch.forward_mode.is_decode() else None
        return disabled

    model.ModelRunner.forward = observed_forward
    FullCudaGraphBackend.replay = observed_replay
    scheduler.process_input_requests = observed_process
    scheduler.ingest_requests = observed_ingest
    scheduler.is_disable_overlap_for_batch = observed_policy


class _SchedulerLoader:
    def __init__(self, loader):
        self.loader = loader

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        install_scheduler(module.Scheduler)


class _SchedulerFinder:
    def find_spec(self, fullname, path, target=None):
        if fullname != SCHEDULER:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None:
                    raise ImportError("arrival Scheduler has no concrete loader")
                spec.loader = _SchedulerLoader(spec.loader)
                return spec
        raise ImportError("cannot locate the MiniMax arrival Scheduler")


def install_import_hook():
    if CONFIG_ENV not in os.environ:
        return False
    register_variant()
    if SCHEDULER in sys.modules:
        install_scheduler(sys.modules[SCHEDULER].Scheduler)
        return True
    if not any(isinstance(finder, _SchedulerFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _SchedulerFinder())
    return True
