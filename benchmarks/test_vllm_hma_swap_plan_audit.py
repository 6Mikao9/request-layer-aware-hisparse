import json
from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks.vllm_hma_swap_plan_audit import LayerPlan, SwapPlanAudit, layer_plans, summarize_layer


def test_hot_payload_sample_masks_tail_and_detects_bytes_without_resident_rows():
    from benchmarks.vllm_hma_swap_plan_audit import sample_selected_hot_payload
    host = torch.arange(4 * 128 * 256).reshape(4, 128 * 256).to(torch.bfloat16)
    hot = torch.zeros((5, 128, 256), dtype=torch.bfloat16)
    hot[2].copy_(host[1].view(128, 256))
    runtime = NS(hot=NS(cache=hot), host_cache=host,
                 request_state_indices=torch.tensor([0], dtype=torch.int32),
                 hot_block_table=torch.tensor([[2]], dtype=torch.int32),
                 index_group=NS(device_global_indices=torch.tensor([[128]], dtype=torch.int32)))
    handle = NS(mirror_slot_mapping=torch.tensor([128 + 65]),
                req_id_per_token=torch.tensor([0]), num_actual_tokens=1)
    plan = LayerPlan(0, torch.tensor([0], dtype=torch.int32),
                     torch.tensor([[256, 384]], dtype=torch.int32), 5, 128, 128, 512,
                     runtime.hot_block_table, 1, runtime, handle)
    row = sample_selected_hot_payload(plan, 1)
    assert row['sampled_hot_blocks'] == 1 and row['sampled_token_rows'] == 3
    assert row['compared_bytes'] == 3 * 512 and row['differing_bytes'] == 0
    from benchmarks.vllm_hma_swap_plan_audit import install_payload_write_snapshot

    class Worker:
        def _clear_forward_mirror_state(self):
            for handle in self.cache_handles:
                handle.num_actual_tokens = 0
                handle.req_id_per_token = None

    worker = Worker()
    worker.cache_handles = [handle]
    install_payload_write_snapshot(Worker)
    installed = Worker._clear_forward_mirror_state
    install_payload_write_snapshot(Worker)
    assert Worker._clear_forward_mirror_state is installed
    mapping = handle.mirror_slot_mapping
    worker._clear_forward_mirror_state()
    assert handle.num_actual_tokens == 0 and handle.req_id_per_token is None
    assert handle._hisparse_payload_last_write[0] is mapping
    assert sample_selected_hot_payload(plan, 1) == row
    hot[2, 31, 0] = 0
    row = sample_selected_hot_payload(plan, 1)
    assert row['differing_rows'] == 1 and row['differing_bytes'] > 0
    runtime.index_group.device_global_indices.fill_(-1)
    row = sample_selected_hot_payload(plan, 1)
    assert row['sampled_token_rows'] == 0 and row['invalidated_selected_hot_keys'] == 1


def test_block_stride_and_nominal_payload_include_all_token_rows():
    plan = LayerPlan(5,torch.tensor([2,1,99],dtype=torch.int32),
                     torch.tensor([[0,256,-1],[512,1024,-2],[0,0,0]],dtype=torch.int32),
                     blocks=4,attention_stride=256,token_rows_per_block=128,bytes_per_token_row=512)
    summary=summarize_layer(plan,2)
    assert summary["requested_swap_blocks"]==3
    assert summary["requested_swap_token_rows"]==384
    assert summary["nominal_payload_bytes"]==196608
    assert summary["selected_nonnegative"]==4
    assert summary["selected_valid_in_range"]==3
    assert summary["selected_out_of_range"]==1 and summary["unexpected_negative_indices"]==1
    plan.indices[0,0]=1
    assert summarize_layer(plan,2)["selected_out_of_range"]==2
    plan.counts[0]=3
    bad=summarize_layer(plan,2)
    assert bad["invalid_swap_count_rows"]==1 and bad["nominal_payload_bytes"] is None


def test_layer_discovery_rejects_shared_scratch_even_if_layer_ids_differ():
    def make():
        backing=torch.empty((4,128,256),dtype=torch.bfloat16)
        view=NS(cache=backing,block_size=128,attention_block_stride=128)
        shared=NS(swap_counts=torch.zeros(2,dtype=torch.int32),
                  physical_topk_indices=torch.zeros((2,2),dtype=torch.int32))
        rt=NS(hot=view,logical_block_size=128,index_group=NS(shared_topk=shared,followers=[]),
              is_group_leader=True)
        return NS(runtime=rt,view=view)

    names=["model.layers.0.attn","model.layers.1.attn"]
    context=dict(zip(names,(make(),make())))
    worker=NS(kv_cache_config=NS(kv_cache_groups=[NS(role=NS(value="hisparse_source"),layer_names=names)]),
              compilation_config=NS(static_forward_context=context))
    assert [item.layer for item in layer_plans(worker,dict.__getitem__,expected_layers=2)]==[0,1]
    context[names[1]].runtime.index_group.shared_topk.swap_counts=(
        context[names[0]].runtime.index_group.shared_topk.swap_counts
    )
    with pytest.raises(ValueError,match="aliased"):
        layer_plans(worker,dict.__getitem__,expected_layers=2)


def test_audits_only_first_full_and_named_dispatches_with_collective_votes(tmp_path,monkeypatch):
    from benchmarks import vllm_hma_swap_plan_audit as audit_module

    audit=SwapPlanAudit(2,tmp_path)
    plan=LayerPlan(0,torch.tensor([1,0],dtype=torch.int32),
                   torch.tensor([[128,256],[-1,256]],dtype=torch.int32),
                   blocks=4,attention_stride=128,token_rows_per_block=128,bytes_per_token_row=512)
    monkeypatch.setattr(audit_module,"layer_plans",lambda *args:[plan])
    calls=[]
    for dispatch, batch in ((1,1),(2,2),(3,2),(96,1),(127,2),(128,2)):
        audit.after_dispatch((dispatch,batch,dispatch,dispatch),[],None,None,rank=0,
                             synchronize=lambda:calls.append("sync"),
                             vote=lambda value:calls.append(value) or value)
    assert calls==["sync",True,True]*3
    assert {item.name for item in tmp_path.iterdir()}=={
        f"swap-plan-rank-0-dispatch-{dispatch}.json" for dispatch in (2,96,128)
    }
    result=json.loads((tmp_path/"swap-plan-rank-0-dispatch-96.json").read_bytes())
    assert result["actual_batch"]==1 and result["timing_qualified"] is False
    assert result["layers"][0]["nominal_payload_bytes"]==65536
    assert result["layers"][0]["selected_nonnegative"]==2
