from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks.vllm_hma_post_admission_audit import (
    ENV, FAILFAST_ENV, PostAdmissionHostAudit, compare_host_layer, from_environment,
)
from benchmarks.vllm_hma_ssd import Identity


def test_chunked_logical_readback_counts_changed_bytes_and_checks_source(tmp_path):
    source = tmp_path / "sealed"
    values = np.arange(24,dtype=np.uint8).reshape(6,4)
    source.write_bytes(values.tobytes())
    checksum = sha256(values.tobytes()).hexdigest()
    slots = np.array([7,1,5,2,6,4])
    live = np.zeros((8,4),dtype=np.uint8)
    live[slots] = values
    live[slots[2], :2] = 255
    live[slots[5], 3] = 255
    result = compare_host_layer(source,4,checksum,live,slots,chunk_rows=2)
    assert result["rows"] == 6 and result["changed_bytes"] == 3
    assert result["first_bad_logical_row"] == 2 and result["observed_sha256"] != checksum
    with pytest.raises(ValueError, match="checksum"):
        compare_host_layer(source,4,"0"*64,live,slots)
    with pytest.raises(ValueError, match="invalid admitted"):
        compare_host_layer(source,4,checksum,live,np.array([1,1]))


def _setup(root, *, failfast=False):
    key = "a"*64
    identity = Identity("b"*64,"c"*64,"d"*64,key,3,777,tp=4)
    sealed = root / "private-source" / "rank-0"
    sealed.mkdir(parents=True)
    regions = {}
    hosts = {}
    for layer in range(2):
        values = np.arange(12,dtype=np.uint8).reshape(3,4) + layer
        (sealed/f"main-{layer}").write_bytes(values.tobytes())
        regions[f"main-{layer}"] = [4,sha256(values.tobytes()).hexdigest()]
        slots = np.array([3,1,2])
        live = np.zeros((4,4),dtype=np.uint8)
        live[slots] = values
        hosts[layer] = (live,slots,False)
    (sealed/"receipt.json").write_text(json.dumps(dict(rank=0,identity=asdict(identity),regions=regions)))
    audit = PostAdmissionHostAudit([dict(sha=key,length=3)],root,failfast=failfast,layers=2)
    audit.record_success("private-rid",key,sealed.parent,identity,hosts,"native-resident",0)
    return audit, hosts, sealed


@pytest.mark.parametrize("failfast",[False,True])
def test_predecode_votes_and_preserves_all_layers_before_policy_decision(tmp_path,failfast):
    audit,hosts,sealed = _setup(tmp_path,failfast=failfast)
    hosts[0][0][3,2]=255
    (sealed/"main-1").write_bytes(b"corrupt-file")
    calls=[]
    def execute(progress,verified):
        audit.before_decode(progress,dict.fromkeys(progress,1),verified,rank=0,
                            synchronize=lambda:calls.append("sync"),
                            all_ranks_ok=lambda ok:calls.append(ok) or ok)
    execute({"startup":0},{})
    assert calls==[]
    if failfast:
        with pytest.raises(RuntimeError,match="inspect diagnostic"):
            execute({"private-rid":3},{"private-rid":3})
    else:
        execute({"private-rid":3},{"private-rid":3})
    assert calls==["sync",True,False]
    text=(tmp_path/"post-admission-host-rank-0.json").read_text()
    row=json.loads(text)
    assert row["timing_qualified"] is False and row["local_ok"] is False
    assert row["changed_bytes"]==1 and row["layer_errors"]==1
    assert row["request_rows"][0]["cohort_ordinal"]==1
    assert row["request_rows"][0]["layers"][0]["first_bad_logical_row"]==0
    for private in ("private-rid","private-source","777"):
        assert private not in text
    execute({"private-rid":4},{"private-rid":3})
    assert calls==["sync",True,False]


def test_missing_local_readback_still_votes_at_common_decode_boundary(tmp_path):
    audit,_,_ = _setup(tmp_path)
    votes=[]
    audit.before_decode({"private-rid":3},{"private-rid":1},{},rank=0,synchronize=lambda:None,
                        all_ranks_ok=lambda ok:votes.append(ok) or False)
    assert votes==[False,False]
    row=json.loads((tmp_path/"post-admission-host-rank-0.json").read_text())
    assert row["error_type"]=="ValueError" and row["request_rows"]==[]


def test_refuses_rank_receipt_rewritten_after_import(tmp_path):
    audit,_,sealed = _setup(tmp_path)
    path=sealed/"receipt.json"
    path.write_bytes(path.read_bytes()+b" ")
    audit.before_decode({"private-rid":3},{"private-rid":1},{"private-rid":3},rank=0,
                        synchronize=lambda:None,all_ranks_ok=lambda ok:ok)
    result=json.loads((tmp_path/"post-admission-host-rank-0.json").read_text())
    assert result["error_type"]=="ValueError" and not result["local_ok"]


def test_environment_is_opt_in_profiled_tp4_staged_auto(tmp_path,monkeypatch):
    wave=[dict(sha="a"*64,length=3,tp=4,import_placement="auto",staged_admission=True)]
    monkeypatch.delenv(ENV,raising=False)
    assert from_environment("clean",wave,tmp_path) is None
    monkeypatch.setenv(ENV,"1")
    with pytest.raises(ValueError,match="profiled"):
        from_environment("clean",wave,tmp_path)
    monkeypatch.delenv(FAILFAST_ENV,raising=False)
    assert not from_environment("profiled",wave,tmp_path).failfast
    monkeypatch.setenv(FAILFAST_ENV,"1")
    assert from_environment("profiled",wave,tmp_path).failfast


def test_bound_worker_audits_before_real_execute_model(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    import torch
    import torch.distributed as dist
    import benchmarks
    from benchmarks import vllm_hma_post_admission_audit as diagnostic
    from benchmarks import vllm_hma_wave

    audit,_,_ = _setup(tmp_path)
    wave=tmp_path/"wave.json"
    wave.write_text(json.dumps([dict(sha="a"*64,length=3,tp=4,import_placement="auto",
                                     staged_admission=True,native_dispatch=True)]))
    monkeypatch.setenv(ENV,"1")
    monkeypatch.setenv("VLLM_HMA_WAVE_MODE","profiled")
    monkeypatch.setenv("VLLM_HMA_SSD_D_OUT",str(tmp_path))
    monkeypatch.setenv("VLLM_HMA_SSD_WAVE",str(wave))
    monkeypatch.delenv("HISPARSE_PD_NSYS_RANGE",raising=False)
    monkeypatch.setattr(vllm_hma_wave,"pin_live_engine",lambda:None)
    monkeypatch.setattr(vllm_hma_wave,"configured_span",lambda *args:None)
    monkeypatch.setattr(diagnostic,"from_environment",lambda *args:audit)
    connector=NS(WAVE_READBACKS={"private-rid":3})
    monkeypatch.setattr(benchmarks,"vllm_hma_wave_connector",connector,raising=False)
    gloo=object()
    monkeypatch.setitem(sys.modules,"vllm.distributed",
                        NS(get_tp_group=lambda:NS(world_size=4,cpu_group=gloo)))
    monkeypatch.setitem(sys.modules,"vllm.v1.worker.gpu.cudagraph_utils",
                        NS(ModelCudaGraphManager=type("Graph",(),{"run_fullgraph":lambda *args:None})))
    calls=[]
    monkeypatch.setattr(torch.cuda,"synchronize",lambda device:calls.append(("sync",device)))
    monkeypatch.setattr(dist,"get_rank",lambda:0)

    def vote(votes, value, *, group):
        assert group is gloo
        calls.append(("vote",value))
        votes[:]=[value]*4

    monkeypatch.setattr(dist,"all_gather_object",vote)

    class Worker:
        device="cuda:0"

        def initialize_kv_cache(self,*args):
            pass

        def execute_model(self, output):
            calls.append(("execute",None))
            assert json.loads((tmp_path/"post-admission-host-rank-0.json").read_bytes())["local_ok"]
            return "native-result"

    vllm_hma_wave.bind_worker(NS(GPUModelRunner=Worker))
    output=NS(num_scheduled_tokens={"private-rid":1},
              scheduled_cached_reqs=NS(req_ids=[],num_computed_tokens=[]),
              scheduled_new_reqs=[NS(req_id="private-rid",num_computed_tokens=3)])
    assert Worker().execute_model(output)=="native-result"
    assert calls==[("sync","cuda:0"),("vote",True),("vote",True),("execute",None)]
