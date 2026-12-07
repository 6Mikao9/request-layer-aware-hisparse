import json
from io import BytesIO
from types import SimpleNamespace as N

import pytest
from benchmarks import vllm_hma_batch_producer as producer
from benchmarks import vllm_p_boundary_probe as probe


def test_echo_catches_wrong_original_index(monkeypatch):
    choices=[dict(index=i,token_ids=[22]*513,prompt_token_ids=[1-i],finish_reason="length") for i in (0,1)]
    monkeypatch.setattr(producer,"urlopen",lambda *a,**kw:BytesIO(json.dumps(dict(choices=choices)).encode()))
    with pytest.raises(ValueError,match="prompt IDs"):
        producer.completions("http://local","m",[[0],[1]],513,"fixed-512")


def test_diagnostic_teacher_forces_only_common_prefix(tmp_path,monkeypatch):
    bodies=[]
    def reply(req,timeout):
        body=json.loads(req.data)
        bodies.append(body)
        choices=[dict(index=i,prompt_token_ids=ids,token_ids=[23],finish_reason="length",
                      logprobs=dict(top_logprobs=[{"token_id:22":-0.78,"token_id:23":-0.65}]))
                 for i,ids in enumerate(body["prompt"])]
        return BytesIO(json.dumps(dict(id="id",choices=choices[::-1])).encode())
    monkeypatch.setattr(probe,"urlopen",reply)
    path=tmp_path/"probe"
    probe.diagnose(path,"http://local","m",[[7,8],[5]],1,[3,23],[3,22],1)
    assert [b["prompt"] for b in bodies]==[[[7,8,3],[5]],[[7,8,3],[5]],[[5],[7,8,3]],[[7,8,3]]]
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert rows[0]["choices"][0]["top_margin"]==pytest.approx(.13)
    assert rows[0]["choices"][0]["input_hash"]==producer.ids_hash([7,8,3])


def test_scheduler_trace_binds_both_rounds_without_token_text(tmp_path,monkeypatch):
    import numpy as np
    path=tmp_path/"trace"
    known={}
    monkeypatch.setattr(probe,"sample_rows",lambda *a:[dict(group=0,page_hash="probe")])
    worker=N(req_states=N(req_id_to_index={"first":0,"again":1},
             last_sampled_tokens=np.array([[7],[9]]),all_token_ids=N(gpu=np.array([[3,4,7],[3,4,9]]))))
    for rid in ("first","again"):
        new=N(req_id=rid,prompt_token_ids=[3,4],num_computed_tokens=0)
        for added,cached,count,computed in (([new],[],2,[]),([],[rid],1,[2])):
            out=N(finished_req_ids=set(),scheduled_new_reqs=added,num_scheduled_tokens={rid:count},
                  scheduled_cached_reqs=N(req_ids=cached,num_computed_tokens=computed,resumed_req_ids=set()),
                  total_num_scheduled_tokens=count)
            probe.observe(path,known,worker,{},out)
    emitted=[json.loads(line)["requests"][0] for line in path.read_bytes().splitlines()]
    assert emitted[1]["prompt_hash"]==emitted[3]["prompt_hash"]
    assert emitted[1]["request_instance"]!=emitted[3]["request_instance"]
    assert [r["first_token"] for r in emitted if "first_token" in r]==[7,9]

def test_shareable_summary_contains_no_ids_or_hashes(tmp_path):
    key="private-prompt-hash"
    matrix=dict(prompt_hashes=[key],matched_prefix=[[0]],original_boundary=[12345],repeated_boundary=[12346])
    (tmp_path/"batch-0-original-control.private.json").write_text(json.dumps(matrix))
    events=[]
    for i,token in enumerate((12345,12346)):
        row=dict(prompt_hash=key,request_instance=f"private-instance-{i}",computed=10,count=1,
                 prompt_length=10,slot=i,first_token=token,history_token=token,
                 groups=[dict(group=0,role="main",page_hash=str(i),layer_sample_hash={"0":"same"})])
        events.append(json.dumps(dict(requests=[row])))
    for rank in range(4):
        (tmp_path/f"boundary-rank-{rank}.private.jsonl").write_text("\n".join(events))
    result=probe.summary(tmp_path)
    assert result["ranks"][0]["same_sampled_layer_bytes"]
    assert not result["ranks"][0]["same_physical_page_tables"]
    assert not result["ranks"][0]["same_native_boundary"]
    assert "private" not in json.dumps(result) and "12345" not in json.dumps(result)

def test_native_sampler_owner_binding_before_inplace_mutation(tmp_path):
    import torch
    trace = probe.PairTrace(tmp_path, "target", 2)
    trace.pending["original"] = (0, 1)
    local = N(num_reqs=1, req_ids=["original"], idx_mapping_np=[13], num_draft_tokens=0)
    global_batch = N(num_reqs=2, req_ids=["neighbor", "original"], idx_mapping_np=[11,13],
                     logits_indices=torch.tensor([2, 3]))
    logits = torch.tensor([[1., 3., 2.]])
    hidden = torch.arange(12).view(4, 3)
    calls = []
    def sampler(vec, batch):
        calls.append(batch)
        vec.fill_(99)
        return N(sampled_token_ids=torch.tensor([[1]]))
    out = trace.sample(sampler, logits, local, hidden, global_batch)
    row = json.loads((tmp_path/"native-sampler-rank-2.private.jsonl").read_bytes())
    assert calls == [local] and out.sampled_token_ids.item() == row["actual"] == 1
    assert (row["request_index"],row["sampler_index"],row["ordinal"]) == (1,0,1)
    assert row["top_two_ids"] == [1,2] and row["margin"] == 1
    assert row["hidden_sha256"] == probe.hashlib.sha256(hidden[3].numpy().tobytes()).hexdigest()


def test_compare_all_sealed_rows_including_middle_and_partial_chunk(tmp_path):
    import numpy as np
    rank = tmp_path/"rank-0"
    rank.mkdir()
    slots = np.arange(1002)[::-1][:997]
    view = np.arange(1002*3,dtype=np.uint8).reshape(1002,3)
    original = view[slots].tobytes()
    (rank/"main-2").write_bytes(original)
    receipt = dict(rank=0, identity=dict(input_ids_sha256="abc",prompt_tokens=len(slots)),
                   regions={"main-2":[3,probe.hashlib.sha256(original).hexdigest()]})
    (rank/"receipt.json").write_text(json.dumps(receipt))
    view[slots[400],:2] ^= 7
    view[slots[-1],0] ^= 3
    assert probe.compare_sealed(tmp_path,0,{("main",2):(view,slots)},"abc",len(slots)) == {
        "main-2":dict(changed_chunks=2,changed_rows=2,changed_bytes=3)}
    (rank/"main-2").write_bytes(original[:-1])
    with pytest.raises(ValueError,match="short"):
        probe.compare_sealed(tmp_path,0,{("main",2):(view,slots)},"abc",len(slots))
