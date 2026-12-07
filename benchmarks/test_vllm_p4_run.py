import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmarks import vllm_p4_run as r
from benchmarks.vllm_test_geometry_fixtures import minimax_config


@pytest.fixture
def planned(tmp_path):
    model=tmp_path/"model"
    model.mkdir()
    (model/"config.json").write_text(json.dumps(minimax_config()))
    (model/"tokenizer.json").write_text("{}")
    argv=tmp_path/"argv"
    argv.write_text(json.dumps(["vllm","serve","previous","--attention-config",
               '{"hisparse_config":{"host_pool_gib":16,"device_buffer_size":4096,"eager_host_mirror":true}}',
               "--compilation-config",'{"mode":3,"cudagraph_capture_sizes":[1,2,4,8]}']))
    workload=tmp_path/"matched"
    workload.write_text('{"input_ids":[1,2]}\n{"input_ids":[3,4]}\n')
    weights=tmp_path/"weights"
    weights.write_text("attested-weights")
    pool=tmp_path/"pool"
    pool.write_text(json.dumps(dict(groups=[["host",128],["gpu",64]],host_stride=3932160)))
    return dict(model=model,argv=argv,workload=workload,weights=weights,out=tmp_path/"fresh",batch=2,
                head_gib=None,devices="0,1,2,3",alias="m",port=18931,pool_geometry=pool)


def test_real_argv_and_budget(planned):
    data=r.plan(**planned)
    assert data["host_sizing"]["required_blocks"]==11
    assert data["head_gib"]==42/1024
    cmd=data["effective_command"]
    assert cmd[cmd.index("--max-num-seqs")+1]=="2"
    h=json.loads(cmd[cmd.index("--attention-config")+1])["hisparse_config"]
    assert h==dict(host_pool_gib=4*42/1024,device_buffer_size=4096,eager_host_mirror=True)
    assert json.loads(cmd[cmd.index("--compilation-config")+1])["cudagraph_capture_sizes"]==[1,2]
    with pytest.raises(ValueError,match="below"):
        r.plan(**dict(planned,head_gib=.001))


def test_changed_plan_source_or_used_directory(planned,tmp_path):
    path=tmp_path/"plan"
    r.save(path,r.plan(**planned))
    assert r.identity(path,r.sha(path))["batch"]==2
    with pytest.raises(ValueError,match="SHA"):
        r.identity(path,"0"*64)
    planned["weights"].write_text("changed")
    with pytest.raises(ValueError,match="changed"):
        r.identity(path,r.sha(path))
    planned["out"].mkdir()
    with pytest.raises(ValueError,match="new output"):
        r.plan(**planned)


def test_live_budget_proof_precedes_requests(planned,tmp_path,monkeypatch):
    path=tmp_path/"plan"
    p=r.plan(**planned)
    r.save(path,p)
    out=Path(p["out"])
    def launch(cmd,**kwargs):
        assert "--execute" in cmd and "original-prompt" in cmd and "fixed-512" in cmd
        cap=out/"capture"
        cap.mkdir()
        r.save(cap/"launch.json",dict(command=p["effective_command"]))
        return SimpleNamespace(poll=lambda:None,pid=33,wait=lambda **kw: 0)
    monkeypatch.setattr(r.subprocess,"Popen",launch)
    monkeypatch.setattr(r,"urlopen",lambda *a,**k:BytesIO(b'{"data":[{"id":"m"}]}'))
    monkeypatch.setattr(r,"validate_receipts",lambda *a:dict(configured_total_bytes=16<<30))
    monkeypatch.setattr(r.os,"killpg",lambda *a:None,raising=False)
    monkeypatch.setattr(r.subprocess,"run",lambda *a,**k:pytest.fail("issued capture before validating budget"))
    with pytest.raises(ValueError,match="allocation differs"):
        r.execute(path,r.sha(path),1)
    assert not (out/"complete.json").exists()

def test_prior_p4_log_supplies_geometry(planned,tmp_path):
    log=tmp_path/"server.log"
    log.write_text("HiSparse HMA: shared host pool, 16.0 GiB logical, 16.0 GiB physical per pool (4369 blocks, 3932160-byte stride); 11.4 GiB shared GPU indexer/resident/hot pool\n")
    data=r.plan(**dict(planned,pool_geometry=None,host_layout_log=log))
    assert data["host_sizing"]["host_page_tokens"]==128
    assert data["host_sizing"]==r.plan(**planned)["host_sizing"]


@pytest.mark.parametrize("skip_repeat,allow_differences", [(False, False), (False, True), (True, True)])
def test_execute_forwards_auxiliary_policy(planned,tmp_path,monkeypatch,skip_repeat,allow_differences):
    path=tmp_path/"plan"
    p=r.plan(**planned)
    r.save(path,p)
    out=Path(p["out"])
    cap=out/"capture"
    commands=[]

    def launch(cmd,**kwargs):
        commands.append(cmd)
        cap.mkdir()
        r.save(cap/"launch.json",dict(command=p["effective_command"]))
        for rank in range(4):
            r.save(cap/f"p-capacity-rank-{rank}.json",dict(
                groups=[["host",128]],host_stride=3932160,host_blocks=11))
        return SimpleNamespace(poll=lambda:None,pid=33,wait=lambda **kw:0)

    def capture(cmd,**kwargs):
        commands.append(cmd)
        entries=[dict(capture=str(cap/key)) for key in p["input_hashes"]]
        r.save(cap/"completed-cohort.json",entries)
        r.save(cap/"cohort.json",entries)

    monkeypatch.delenv("VLLM_HMA_TRACE_BOUNDARY",raising=False)
    monkeypatch.setattr(r.subprocess,"Popen",launch)
    monkeypatch.setattr(r.subprocess,"run",capture)
    monkeypatch.setattr(r,"urlopen",lambda *a,**k:BytesIO(b'{"data":[{"id":"m"}]}'))
    monkeypatch.setattr(r,"validate_receipts",
                        lambda root,tp:dict(configured_total_bytes=int(p["total_host_gib"]*2**30)) if tp==4 else {})
    monkeypatch.setattr(r.os,"killpg",lambda *a:None,raising=False)
    r.execute(path,r.sha(path),1,allow_output_differences=allow_differences,skip_auxiliary_repeat=skip_repeat)

    assert len(commands)==2
    for cmd in commands:
        assert "fixed-512" in cmd and "native-continuation" in cmd
        assert ("--allow-output-differences" in cmd)==allow_differences
        assert ("--cross-check-first" in cmd)==(not skip_repeat)
        assert ("original-prompt" in cmd)==(not skip_repeat)
    receipt=json.loads((out/"execution.json").read_bytes())
    assert receipt["allow_output_differences"] is allow_differences
    assert receipt["skip_auxiliary_repeat"] is skip_repeat
    assert (out/"complete.json").exists()
