import json

import pytest

from benchmarks.vllm_c_boundary_summary import read_run


def write(path,value):
    path.write_text(json.dumps(value))


def completed(root):
    root.mkdir()
    initial=dict(event="prompt_placement",before_decode_ordinal=1,decode_barrier_released=True,
                 verified=2,initial_native_resident=2,initial_native_host=0,completed_eviction_pages=0,
                 placement=dict(requests=2,resident_manager_pages=150,host_only_manager_pages=0,
                                requests_with_host_only_pages=0,private_rid="secret-rid"))
    mixed=dict(initial,before_decode_ordinal=189,completed_eviction_pages=3,
               placement=dict(initial["placement"],resident_manager_pages=147,host_only_manager_pages=3,
                              requests_with_host_only_pages=1))
    terminal=dict(event="trace_complete",scheduled_decode_ordinals=512,verified=2,pending_native_work=False,
                  after_native_output=dict(requests_remaining=0,pending_native_work=False),
                  final_prompt_placement=mixed["placement"],completed_eviction_pages=3)
    (root/"staged-admission.jsonl").write_text("\n".join(map(json.dumps,(initial,mixed,terminal))))
    for rank in range(4):
        write(root/f"clean-decode-{rank}.json",dict(
            rank=rank,startup_steps_excluded=rank,steps=[[ordinal,2,ordinal!=1] for ordinal in range(1,513)]))
    write(root/"launch.json",["vllm","serve","secret-model-path","--max-model-len=12928"])
    report=dict(mode="clean",output_policy="fixed-512",max_tokens=512,pair_sha256="a"*64,
                evidence=dict(tp=4,cache_mode="hybrid",native_hisparse_enabled=True,
                              import_placement="auto",requests=2,rank_imports=8,
                              host_only_layer_rows_per_rank=[0]*4,
                              import_placement_paths={"native-host":0,"native-resident":2},
                              staged_admission=dict(prompt_placement_snapshots=[initial,mixed],trace_complete=terminal),
                              full_batch_graph_steps_per_rank=511,pure_decode_steps_per_rank=[512]*4,
                              steady_graph_steps_after_32_per_rank=[480]*4,
                              startup_steps_excluded_per_rank=list(range(4)),measured_graph_steps_per_rank=256),
                timing=dict(batch=2,warm_tokens=32,intervals=256,observed_tokens=512,
                            client_wave_tpot_ms=1000/256,client_decode_tokens_s=512,
                            per_request=[dict(rid="secret-rid",token_ids=[1234])],
                            client_cadence=dict(batch=2,warm=32,steps=256,whole_window_seconds=1,
                                                measured_coalesced_updates=0,observed_request_intervals=512)),
                output_comparison=dict(exact_match=False,divergent_requests=2,first_differing_ordinal=1),
                producer_auxiliary_differences=[])
    write(root/"performance-complete.json",report)
    return report


def test_reader_binds_ordinal_proof_and_publishes_only_aggregates(tmp_path):
    root=tmp_path/"run"
    completed(root)
    result=read_run(root)
    assert result["fixed_context_length"]==12928
    assert result["accuracy"]["status"]=="performance_only"
    assert result["graph"]["measured_first_d_ordinal"]==33
    assert result["graph"]["measured_last_d_ordinal"]==288
    assert result["graph"]["measured_full_graph_steps_per_rank"]==[256]*4
    assert result["placement"]["initial_import_paths"]["native_host"]==0
    assert result["placement"]["first_snapshot_with_mixed_prompt_before_d_ordinal"]==189
    assert result["placement"]["final_confirmed_prompt_placement"]["host_only_manager_pages"]==3
    assert result["client"]["mean_wave_tpot_ms"]==1000/256
    published=json.dumps(result)
    assert "secret" not in published and "token_ids" not in published


def test_reader_rejects_eager_measured_step_or_mismatched_proof(tmp_path):
    root=tmp_path/"run"
    completed(root)
    file=root/"clean-decode-3.json"
    rank=json.loads(file.read_bytes())
    rank["steps"][32][2]=False
    write(file,rank)
    with pytest.raises(ValueError,match="non-full graph"):
        read_run(root)
    rank["steps"][32][2]=True
    write(file,rank)
    with (root/"staged-admission.jsonl").open("a") as handle:
        handle.write('\n{"event":"prompt_placement"}\n')
    with pytest.raises(ValueError,match="completed trace"):
        read_run(root)


def test_reader_does_not_promote_performance_only_to_accuracy_completion(tmp_path):
    root=tmp_path/"run"
    completed(root)
    (root/"performance-complete.json").rename(root/"complete.json")
    with pytest.raises(ValueError,match="accuracy status"):
        read_run(root)


def test_native_c16_keeps_partial_and_empty_rounds_and_fixed_client_window(tmp_path):
    from benchmarks.pd_client_cadence import summarize
    from benchmarks.vllm_hma_wave import verify
    from benchmarks.vllm_native_dispatch import NativeDecodeGraph, SCHEMA, request_key

    root=tmp_path/"native"
    report=completed(root)
    wave=[dict(sha=f"private-input-{i}",length=128+i,first=7,tp=4,import_placement="auto",
               native_dispatch=True,staged_admission=True) for i in range(16)]
    write(root/"wave.json",wave)
    readbacks={f"private-request-{i}":row["length"] for i,row in enumerate(wave)}
    rows=[]
    for ordinal in range(1,513):
        if ordinal==248:
            rows.extend([(ordinal,range(2),True),(ordinal,range(0),True),
                         (ordinal,range(2,16),True)])
        else:
            rows.append((ordinal,range(16),False))
    placement=report["evidence"]["staged_admission"]["prompt_placement_snapshots"][0]
    placement.update(before_dispatch_round=1,verified=16,initial_native_resident=16)
    placement["placement"]["requests"]=16
    terminal=dict(report["evidence"]["staged_admission"]["trace_complete"],
                  dispatch_schema=SCHEMA,scheduled_decode_ordinals=513,dispatch_rounds=514,
                  scheduled_d_tokens=8192,per_request_d_tokens=512,verified=16,
                  final_prompt_placement=placement["placement"])
    schedules=[dict(event="native_decode_dispatch",round=index,start_ns=index*100,
                    end_ns=index*100+50,pending_before=spill,pending_after=spill,
                    progress=[[i+1,ordinal] for i in indices])
               for index,(ordinal,indices,spill) in enumerate(rows,1)]
    (root/"staged-admission.jsonl").write_text("\n".join(map(json.dumps,[placement,*schedules,terminal])))
    for rank in range(4):
        graph=NativeDecodeGraph(16)
        for i,row in enumerate(wave):
            key=request_key(f"private-request-{i}")
            write(root/f"import-{key}-{rank}.json",dict(
                key=row["sha"],rank=rank,ok=True,world_size=4,cache_mode="hybrid",
                tokens=row["length"],first=7,staged_admission=True,import_placement="auto",
                placement_path="native-resident",native_hisparse_enabled=True,host_only_layer_rows=0))
        for ordinal,indices,spill in rows:
            progress={f"private-request-{i}":wave[i]["length"]+ordinal-1 for i in indices}
            if progress:
                done=graph.observe(progress,[1]*len(indices),[] if spill or ordinal==1 else [16],readbacks)
        assert done
        write(root/f"native-decode-{rank}.json",graph.receipt(rank))

    def cadence(delay):
        return summarize({i:[(n,n*1_000_000+(delay if n>=248 else 0))
                             for n in range(1,513)] for i in range(16)},32,256)

    stalled=cadence(100_000_000)
    report["dispatch_schema"]=SCHEMA
    report["timing"].update(batch=16,observed_tokens=4096,client_cadence=stalled,
                            client_wave_tpot_ms=stalled["whole_window_seconds"]*1000/256,
                            client_decode_tokens_s=4096/stalled["whole_window_seconds"])
    report["evidence"]=verify(root,wave,clean=True,tp=4,warm=32,intervals=256)
    write(root/"performance-complete.json",report)
    public=read_run(root)
    assert public["client"]["measured_d_tokens"]==4096
    assert public["client"]["whole_window_seconds"]-cadence(0)["whole_window_seconds"]==pytest.approx(0.1)
    assert public["graph"]["actual_b_histogram"]=={0:1,2:1,14:1,16:511}
    assert public["graph"]["spill_pending_rounds"]==3
    assert dict(actual_b=2,graph_bucket=None,steps=1) in public["graph"]["ranks"][3]["execution"]
    assert "private-request" not in json.dumps(public)

    bad=root/"native-decode-3.json"
    receipt=json.loads(bad.read_bytes())
    receipt["steps"][247]["progress"].clear()
    write(bad,receipt)
    with pytest.raises(ValueError,match="differs from scheduler dispatch"):
        read_run(root)


def test_native_rank_caches_request_keys_at_first_verified_step(monkeypatch):
    from benchmarks import vllm_native_dispatch as native

    calls = []
    monkeypatch.setattr(native, "request_key", lambda rid: calls.append(rid) or rid)
    graph = native.NativeDecodeGraph(2)
    readbacks = {"a": 128, "b": 129}
    graph.observe({"a": 128}, [1], [], readbacks)
    graph.observe({"a": 129, "b": 129}, [1, 1], [2], readbacks)
    assert calls == ["a", "b"]


@pytest.mark.parametrize("fail", [False, True])
def test_native_scheduler_receipt_flushes_only_at_completion_or_exception(tmp_path,monkeypatch,fail):
    from types import SimpleNamespace as NS
    from benchmarks import vllm_hma_admission_boundary as admission
    from benchmarks.vllm_hma_wave_overlay import install_staged_scheduler_class

    wave=tmp_path/"wave.json"
    write(wave,[dict(sha="a",length=128,tp=4,import_placement="auto",
                     staged_admission=True,native_dispatch=True)])
    monkeypatch.setenv("VLLM_HMA_SSD_WAVE",str(wave))
    monkeypatch.setenv("VLLM_HMA_SSD_D_OUT",str(tmp_path))

    class Scheduler:
        def __init__(self):
            self.requests={"rid":object()}
            self.kv_cache_manager=NS(hisparse_coordinator=NS(has_pending_work=lambda:False))

        def update_from_output(self):
            self.requests.clear()

    def install(scheduler,lengths,source_root,*,emit,debug_terminal_admission=False):
        assert debug_terminal_admission is False
        scheduler.emit=emit

        def schedule():
            emit(dict(event="native_decode_dispatch"))
            if fail:
                raise ValueError("native failure")
            emit(dict(event="trace_complete"))

        scheduler.schedule=schedule
        return NS(admitted={"rid":object()})

    monkeypatch.setattr(admission,"install_scheduler_hooks",install)
    install_staged_scheduler_class(Scheduler,tmp_path/"core"/"sched"/"scheduler.py")
    scheduler=Scheduler()
    trace=tmp_path/"staged-admission.jsonl"
    scheduler.emit(dict(event="prompt_placement",before_decode_ordinal=1))
    assert trace.read_text()==""
    if fail:
        with pytest.raises(ValueError,match="native failure"):
            scheduler.schedule()
        assert [json.loads(row)["event"] for row in trace.read_text().splitlines()]==[
            "prompt_placement","native_decode_dispatch"]
    else:
        scheduler.schedule()
        assert trace.read_text()==""
        scheduler.update_from_output()
        terminal=json.loads(trace.read_text().splitlines()[-1])
        assert terminal["after_native_output"]["requests_remaining"]==0
