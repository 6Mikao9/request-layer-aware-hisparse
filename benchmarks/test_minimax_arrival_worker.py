import json
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest

from benchmarks import minimax_arrival_import_wave as wave, minimax_arrival_worker as worker
from benchmarks.test_minimax_arrival_manifest import fixture, plan


def test_installed_scheduler_passes_context_gpu_to_staging_for_all_ranks(tmp_path, monkeypatch):
    import torch.distributed as dist
    from benchmarks import minimax_arrival_cache, minimax_host_headroom

    group = object()
    context = NS(rank=None, device=None)
    gpu_ids = [7, 2, 5, 0, 6, 4, 3, 1]
    snapshots = []

    class Scheduler:
        def __init__(self, rank):
            context.rank = rank
            context.device = NS(gpu_id=gpu_ids[rank])
            self.disagg_decode_transfer_queue = NS(tp_rank=rank, gloo_group=group)
            self.enable_overlap = True
            self.model_config = NS(model_path=str(tmp_path))
            assert not hasattr(self, "gpu_id")

    sglang = ModuleType("sglang")
    srt = ModuleType("sglang.srt")
    disagg = ModuleType("sglang.srt.disaggregation")
    disagg.decode = NS(__file__=str(tmp_path / "decode.py"))
    runtime_context = ModuleType("sglang.srt.runtime_context")
    runtime_context.get_device = lambda: context.device
    modules = {"sglang": sglang, "sglang.srt": srt, disagg.__name__: disagg,
               runtime_context.__name__: runtime_context, worker.SCHEDULER: NS(Scheduler=Scheduler)}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def report(rank):
        return dict(numa_node=rank // 4, node_budget=dict(headroom_bytes=79 if rank == 7 else 80),
                    host=dict(MemAvailable_bytes=200, visible_cgroup_v2=[]))

    def snapshot(*, gpu_id):
        assert gpu_id == gpu_ids[context.rank]
        snapshots.append(gpu_id)
        return report(context.rank)

    def gather(votes, value, *, group):
        assert value["rank"] == context.rank
        assert value["error"] is None
        for rank in range(8):
            votes[rank] = value if rank == context.rank else dict(
                rank=rank, snapshot=report(rank), error=None)

    monkeypatch.setenv(worker.CONFIG_ENV, "unit-test")
    monkeypatch.setattr(worker, "register_variant", lambda: {})
    monkeypatch.setattr(worker, "read_pinned", lambda *_: b"")
    monkeypatch.setattr(worker, "_CONFIG", dict(
        events_dir=str(tmp_path), model_sha256="test", stage_peaks=[16] * 8, max_staging_bytes=16,
        staging_runtime_reserve_bytes_per_rank=4,
        cache_plan=dict(resources=dict(source_bank_bytes_per_rank=15))))
    monkeypatch.setattr(minimax_host_headroom, "staging_snapshot", snapshot)
    monkeypatch.setattr(dist, "get_world_size", lambda candidate: 8 if candidate is group else 0)
    monkeypatch.setattr(dist, "get_backend", lambda candidate: "gloo" if candidate is group else "nccl")
    monkeypatch.setattr(dist, "barrier", lambda *, group: None)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(minimax_arrival_cache.ArrivalCache, "load",
                        lambda *_args, **_kwargs: pytest.fail("staging allocated after a rejected vote"))

    assert worker.install_import_hook()
    for rank in range(8):
        with pytest.raises(RuntimeError, match="cannot be admitted on all eight ranks"):
            Scheduler(rank)
        vote = json.loads((tmp_path / f"arrival-stage-vote-rank-{rank}.json").read_text())
        assert vote["phases"]["bootstrap"]["need_by_node"] == {"0": 80, "1": 80}
        assert not vote["phases"]["bootstrap"]["fits_all_nodes"]
    assert snapshots == gpu_ids


def test_config_merges_aliases_without_replacing_the_original_wave(tmp_path, monkeypatch):
    def save(name, value):
        path = tmp_path / name
        raw = json.dumps(value).encode()
        path.write_bytes(raw)
        return {"path": str(path), "sha256": worker.digest(raw)}

    entries, capsule = fixture()
    model_sha = "a" * 64
    for e in entries:
        ref = save(e["rid"], dict(model_config_sha256=model_sha, prompt_tokens=e["length"],
                                  input_sha256=e["input_sha"], first_token_id=e["first"]-1))
        e.update(manifest=ref["path"], sha=ref["sha256"])
        capsule["requests"][e["rid"]]["selector_manifest"] = e["sha"]
    capsule["identity"] = worker.digest(json.dumps([(e["sha"], e["input_sha"]) for e in entries]).encode())
    save("manifest.json", capsule)
    spec = dict(schema="minimax-arrival-worker-v1", wave=save("wave.json", entries),
                qualification_plan=save("qual.json", plan(entries, capsule, run_id="qual",
                                                            target_rps=16, warmup_s=0, measured_s=1)),
                plan_paths=[save("point.json", plan(entries, capsule, run_id="point"))],
                capsule_root=str(tmp_path), events_dir=str(tmp_path))
    ref = save("config.json", spec)
    frozen = worker.load_config(ref["path"], ref["sha256"])
    assert len(frozen["source_entries"]) == 32 and len(frozen["cache_plan"]["arrivals"]) == 38
    monkeypatch.setattr(worker, "_CONFIG", frozen)
    assert worker.entry("arrival-qual-00000000") | {"rid": "source-0"} == (
        entries[0] | {"source_rid": "source-0", "qualification": True})
    assert worker.entry("arrival-point-00000000")["qualification"] is False
    with pytest.raises(KeyError):
        worker.entry("source-0")
    spec["plan_paths"] = [spec["qualification_plan"]]
    ref = save("bad.json", spec)
    with pytest.raises(ValueError, match="incompatible provenance"):
        worker.load_config(ref["path"], ref["sha256"])


def test_index_vmm_guard_runs_before_staging_copy(monkeypatch):
    from benchmarks import minimax_arrival_file_handoff as file_handoff
    from runtime import elastic_device, minimax_index_vmm

    calls = []
    cache = NS(restore=lambda *args, **kwargs: calls.append((args, kwargs)) or (23, -0.2))
    rows = object()
    state = {"runtime": object(), "patched": []}
    monkeypatch.setattr(elastic_device.importlib, "import_module", lambda name: file_handoff)

    def validate(runtime, index_rows):
        assert runtime is state["runtime"] and index_rows is rows
        calls.append("guard")

    monkeypatch.setattr(minimax_index_vmm, "validate_import_rows", validate)
    original = file_handoff.restore
    try:
        elastic_device._guard_index_file_restore(state)
        assert file_handoff.restore(None, (cache, {}, True), 0, [1], None, None, None, rows) == (23, -0.2)
        assert calls[0] == "guard" and calls[1][1] == {"readback": True}
    finally:
        file_handoff.restore = original


def test_registration_keeps_pins_and_templates(tmp_path, monkeypatch):
    from runtime import elastic_device, minimax_index_vmm

    monkeypatch.setattr(elastic_device, "_FILE_RECEIVERS", dict(elastic_device._FILE_RECEIVERS))
    monkeypatch.setattr(minimax_index_vmm, "FILE_HANDOFFS", minimax_index_vmm.FILE_HANDOFFS)
    old = dict(elastic_device._FILE_RECEIVERS["b8-overlap-tp8"])
    for name in ("decode.py", "import_replay.py"):
        (tmp_path / name).write_bytes(name.encode())
        elastic_device._FILE_RECEIVERS["b8-overlap-tp8"] = (
            elastic_device._FILE_RECEIVERS["b8-overlap-tp8"] | {name: worker.digest(name.encode())})
    assert worker.prepare_overlay(tmp_path) == worker.register_variant()
    assert "b8-overlap-tp8" in minimax_index_vmm.FILE_HANDOFFS and worker.VARIANT in minimax_index_vmm.FILE_HANDOFFS
    assert old["file_handoff.py"] == elastic_device._FILE_RECEIVERS["b8-overlap-tp8"]["file_handoff.py"]
    for name, sha in worker.TEMPLATE_SHA.items():
        worker.read_pinned(tmp_path / name, sha)
    (tmp_path / "decode.py").write_bytes(b"drift")
    with pytest.raises(ValueError, match="SHA256"):
        worker.prepare_overlay(tmp_path)


@pytest.mark.parametrize("hisparse", [False, True])
def test_per_request_publication_with_native_held_fill(monkeypatch, hisparse):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(dist, "all_gather_object", lambda votes,value,group: votes.__setitem__(slice(None),[value]*8))
    monkeypatch.setattr(wave, "entry", lambda rid: {"length":8192, "first":11, "qualification":False})
    a = NS(rid="arrival-a", kv=NS(req_pool_idx=1, kv_committed_len=8192), output_ids=[11])
    b = NS(rid="arrival-b", kv=NS(req_pool_idx=2, kv_committed_len=8192), output_ids=[11])
    fills = [(object(), a), (object(), b)]
    rt = NS(kv=NS(fills=fills)) if hisparse else None
    monkeypatch.setattr(wave, "runtime_for", lambda s: rt)
    s = NS(_minimax_arrival=NS(loop_verified=True, committed={"arrival-a"}, released=set()),
           disagg_decode_transfer_queue=NS(gloo_group=None), enable_hisparse=hisparse,
           hisparse_coordinator=NS(device_buffer_size=4096,_skip_first_backup={1:True}))
    assert wave.release(s,[a]) == ([] if hisparse else [a])
    assert s._minimax_arrival.released == {"arrival-a"} and len(fills) == 2
    for rejected in ([a], [b]):
        with pytest.raises(RuntimeError, match="did not agree"):
            wave.release(s,rejected)


def test_qualifies_only_after_native_fill_no_longer_held(tmp_path):
    calls = []
    q = NS(rid="qual")
    scheduler = NS(disagg_decode_transfer_queue=NS(tp_rank=1), running_batch=None)
    cfg = dict(events_dir=tmp_path, cache_plan={"sources":["a"]}, transport={"qual": ("a",True)})
    cache = NS(payload_bytes=1,peak_payload_bytes=2,allow_nonreadback=lambda: calls.append(True))
    observer = worker.Worker(scheduler,cfg,cache)
    observer.verified.add("a")
    rt = NS(kv=NS(fills=[(object(),q)],mode=[]))
    observer.sample(rt)
    assert not observer.qualified
    rt.kv.fills.clear()
    observer.next_sample = 0
    observer.sample(rt)
    assert not observer.qualified
    observer.released.add("qual")
    rt.kv.fills.append((object(),q))
    observer.next_sample = 0
    observer.sample(rt)
    assert not observer.qualified
    rt.kv.fills.clear()
    observer.next_sample = 0
    observer.sample(rt)
    assert observer.qualified and calls == [True]
    events = [json.loads(line) for line in observer.path.read_text().splitlines()]
    assert [event["event"] for event in events] == ["staged", "layer_state", "qualified"]
    observer.handle.close()
@pytest.mark.parametrize(("node_bytes", "load_error", "expected"), [
    (80, None, "success"),
    (79, None, "admission_failure"),
    (80, "ValueError", "peer_load_failure"),
])
def test_stage_consensus_and_preserved_rank_evidence(tmp_path, node_bytes, load_error, expected):
    from types import SimpleNamespace
    from benchmarks.minimax_arrival_worker import stage_cache

    calls = []

    def snapshot(rank=0):
        return dict(numa_node=rank // 4, node_budget=dict(headroom_bytes=node_bytes),
                    host=dict(MemAvailable_bytes=180, visible_cgroup_v2=[]))

    def gather(destination, local, *, group):
        calls.append("vote")
        destination[0] = local
        for rank in range(1, 8):
            destination[rank] = dict(local, rank=rank, snapshot=snapshot(rank))
        if "load_error" in local:
            destination[7]["load_error"] = load_error

    def load():
        calls.append("load")
        return SimpleNamespace(peak_payload_bytes=16, payload_bytes=15)

    dist = SimpleNamespace(get_world_size=lambda group: 8, get_backend=lambda group: "gloo",
                           barrier=lambda *, group: calls.append("barrier"), all_gather_object=gather)
    cfg = dict(events_dir=str(tmp_path), stage_peaks=[16] * 8, max_staging_bytes=16,
               staging_runtime_reserve_bytes_per_rank=4,
               cache_plan=dict(resources=dict(source_bank_bytes_per_rank=15)))
    if expected == "success":
        assert stage_cache(cfg, 0, object(), dist=dist, snapshot=snapshot, load=load).payload_bytes == 15
    else:
        with pytest.raises(RuntimeError, match="staging"):
            stage_cache(cfg, 0, object(), dist=dist, snapshot=snapshot, load=load)
    assert (tmp_path / "arrival-stage-before-rank-0.json").is_file()
    assert (tmp_path / "arrival-stage-vote-rank-0.json").is_file()
    if expected == "admission_failure":
        assert calls == ["barrier", "vote"]
        assert not (tmp_path / "arrival-stage-after-rank-0.json").exists()
    else:
        assert calls == ["barrier", "vote", "load", "barrier", "vote"]
        assert (tmp_path / "arrival-stage-after-rank-0.json").is_file()
