"""Native P batch tests, including page rounding, order, stop and same-batch controls."""
import json
from io import BytesIO
from pathlib import Path

import pytest
from benchmarks import vllm_hma_batch_producer as p
from benchmarks.vllm_test_geometry_fixtures import minimax_config


def setup(tmp_path, count):
    model = tmp_path/"model"
    model.mkdir()
    (model/"config.json").write_text(json.dumps(minimax_config()))
    (model/"tokenizer.json").write_text("{}")
    inputs = [[i + 1] * (3 + i) for i in range(count)]
    workload = tmp_path/"inputs"
    workload.write_text("".join(json.dumps(dict(input_ids=ids))+"\n" for ids in inputs))
    entries = p.prepare(tmp_path, workload, model, workload, tp=4)
    cfg = dict(reference_mode="native-continuation", cross_check_first=True,
               cross_check_method="original-prompt", output_policy="fixed-512", reference_budget=512,
               producer_batch_size=2)
    (tmp_path/"launch.json").write_text(json.dumps(cfg))
    for rank in range(4):
        cap = dict(groups=[["gpu",128],["gpu",64],["host",256]], gpu_blocks=50,
                   host_blocks=7, gpu_stride=4096,host_stride=16384)
        (tmp_path/f"p-capacity-rank-{rank}.json").write_text(json.dumps(cap))
    for e in entries:
        root=Path(e["capture"])
        ids=json.loads(Path(e["input_ids"]).read_bytes())
        key=p.ids_hash(ids)
        proof=dict(tp=4,rank_regions=120,first_token=ids[0],input_sha256=key)
        (root/"complete.json").write_text(json.dumps(proof))
        for r in range(4):
            out=root/f"rank-{r}"
            out.mkdir()
            receipt=dict(rank=r,identity=dict(input_ids_sha256=key,first_token=ids[0],tp=4,prompt_tokens=len(ids)),
                         regions={f"{kind}-{j}":[] for kind in ("main","index") for j in range(60)})
            (out/"receipt.json").write_text(json.dumps(receipt))
    return entries,inputs


def test_actual_batch_stop_resume_and_same_shape_control(tmp_path, monkeypatch):
    entries,inputs=setup(tmp_path,4)
    calls=[]
    def serve(url,model,prompts,budget,policy):
        calls.append(prompts)
        begin=inputs.index(prompts[0])
        (tmp_path/"STOP_AFTER_CURRENT").touch()
        for rank in range(4):
            row=dict(actual_B=len(prompts),input_hashes=sorted(map(p.ids_hash,prompts)))
            (tmp_path/f"batch-{begin}-native-rank-{rank}.json").write_text(json.dumps(row))
        return [([ids[0]]*513,"length") for ids in prompts]
    monkeypatch.setattr(p,"completions",serve)
    p.drive(tmp_path,"","",512,"fixed-512")
    assert calls==[inputs[:2],inputs[:2]]
    assert json.loads((tmp_path/"completed-cohort.json").read_bytes())==entries[:2]
    assert json.loads(Path(entries[0]["reference"]).read_bytes())["original_prompt_repeated"]
    (tmp_path/"STOP_AFTER_CURRENT").unlink()
    p.drive(tmp_path,"","",512,"fixed-512")
    assert calls[-1]==inputs[2:]
    assert json.loads((tmp_path/"cohort.json").read_bytes())==entries


def test_gpu_and_host_per_group_page_rounding(tmp_path):
    setup(tmp_path,2)
    result=p.check_capacity(tmp_path,[3,4],513,4)
    assert result["gpu"]["required_blocks"]==1+2*(5+9)
    assert result["host"]["required_blocks"]==1+2*3
    with pytest.raises(ValueError, match="fully resident"):
        p.check_capacity(tmp_path,[512,600],513,4)


def test_batch_refuses_serialized_native_calls(tmp_path,monkeypatch):
    setup(tmp_path,2)
    monkeypatch.setattr(p,"completions",lambda *a:[([1]*513,"length"),([2]*513,"length")])
    with pytest.raises(ValueError,match="actual full"):
        p.drive(tmp_path,"","",512,"fixed-512")
    assert not (tmp_path/"completed-cohort.json").exists()


def test_batched_completions_bind_choices_by_index(monkeypatch):
    def respond(request,timeout):
        assert json.loads(request.data)["prompt"]==[[9],[10]]
        choices=[dict(index=i,prompt_token_ids=[[9],[10]][i],token_ids=[i]*513,finish_reason="length") for i in (1,0)]
        return BytesIO(json.dumps(dict(choices=choices)).encode())
    monkeypatch.setattr(p,"urlopen",respond)
    result=p.completions("http://localhost","alias",[[9],[10]],513,"fixed-512")
    assert [tokens[0] for tokens,_ in result]==[0,1]

def test_worker_exports_all_same_step_boundaries(tmp_path,monkeypatch):
    import sys
    import types
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    import numpy as np
    from benchmarks import vllm_hma_producer as prod
    entries,inputs=setup(tmp_path,2)
    for row in entries:
        (Path(row["capture"])/"complete.json").unlink()
    dist=Mock()
    dist.get_world_size.return_value=4
    dist.get_rank.return_value=0
    dist.all_gather_object.side_effect=lambda dest,value: dest.__setitem__(slice(None),[value]*4)
    torch=types.ModuleType("torch")
    torch.distributed=dist
    torch.cuda=Mock()
    monkeypatch.setitem(sys.modules,"torch",torch)
    monkeypatch.setitem(sys.modules,"torch.distributed",dist)
    monkeypatch.setenv("VLLM_HMA_PRODUCER_BATCH","2")
    monkeypatch.setenv("VLLM_HMA_SSD_CAPTURE",str(tmp_path))
    monkeypatch.setattr(prod,"pin_live_engine",lambda:None)
    monkeypatch.setattr(prod,"registered_rows",lambda *a:({},"a"*64))
    saved=Mock()
    monkeypatch.setattr(prod,"capture",saved)
    class Runner:
        def execute_model(self,schedule):
            return schedule
    mod=NS(init_kv_cache=lambda *a: {},GPUModelRunner=Runner)
    prod.install(mod)
    w=Runner()
    w.vllm_config=NS(model_config=NS(model=str(tmp_path/"model"),hf_text_config=minimax_config()["text_config"]))
    lens=list(map(len,inputs))
    data=np.zeros((2,8),dtype=int)
    for i,ids in enumerate(inputs):
        data[i,:len(ids)+1]=ids+[10+i]
    w.req_states=NS(req_id_to_index={"a":0,"b":1},prompt_len=NS(np=lens),prefill_len=NS(np=lens),
                    all_token_ids=NS(gpu=data),last_sampled_tokens=np.array([[10],[11]]))
    step=NS(scheduled_cached_reqs=NS(req_ids=["a","b"],num_computed_tokens=lens,resumed_req_ids=[]),
            num_scheduled_tokens={"a":1,"b":1})
    assert w.execute_model(step) is step
    assert [x.args[0].name for x in saved.call_args_list]==[p.ids_hash(ids) for ids in inputs]
    assert json.loads((tmp_path/"batch-0-native-rank-0.json").read_bytes())["actual_B"]==2
