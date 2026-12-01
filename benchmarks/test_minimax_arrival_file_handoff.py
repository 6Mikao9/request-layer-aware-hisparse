from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from benchmarks import minimax_arrival_file_handoff as handoff


def fixture(monkeypatch, *, rank, failing_rank=None):
    calls = []
    req = NS(rid="test-transport", origin_input_ids=[6, 7], output_ids=[],
             return_sampling_mask=False, return_logprob=False,
             kv=NS(req_pool_idx=0, kv_allocated_len=2, kv_committed_len=2))
    dreq = NS(req=req, is_rebootstrap=False)
    entry = dict(source_rid="test-source", length=2, qualification=True, first=23, sha="sealed")
    ticket, group, main = object(), object(), object()
    index_table = torch.tensor([[4, 8]])
    pool = NS(index_k_layer_id_mapping=range(60), index_kv_layer_id_mapping={})
    claimed = False

    def claim(request):
        nonlocal claimed
        assert request is dreq
        claimed = True
        calls.append("claim_completed_cpu_ticket")
        return ticket

    def settle(request):
        assert request is req and claimed
        calls.append("settle_cpu_ticket")

    def restore(request, actual_rank, ids, host, index, rows, index_rows, *, readback, cpu_ticket):
        assert request is entry and actual_rank == rank and ids == [6, 7]
        assert host is main and index is pool and cpu_ticket is ticket and readback
        assert rows.tolist() == [1, 5] and index_rows.tolist() == [4, 8]
        calls.append("restore")
        return 23, -0.125

    def emit(event, **fields):
        assert event == "commit_prepared"
        assert fields == dict(rid_sha256=handoff.digest(req.rid.encode()), readback_layers=60)
        calls.append(event)
        if rank == failing_rank:
            raise OSError("receipt writer failed")

    worker = NS(committed=set(), verified=set(), cache=NS(restore=restore), emit=emit,
                cpu_imports=NS(claim=claim, settle_request=settle))
    coordinator = NS(is_m3_hisparse=True, skip_io=False, page_size=128, device_buffer_size=4096,
                     token_to_kv_pool_allocator=NS(get_kvcache=lambda: pool), mem_pool_host=main,
                     req_to_host_pool=torch.tensor([[1, 5]]),
                     req_to_token_pool=NS(req_to_token=index_table))
    queue = NS(tp_rank=rank, gloo_group=group, spec_algorithm=NS(is_none=lambda: True),
               scheduler=NS(_minimax_arrival=worker, enable_hisparse=True, hisparse_coordinator=coordinator))
    good = (True, req.rid, entry["sha"], 23, -0.125, True)
    bad = (False, "OSError")
    votes = [bad if peer == failing_rank else good for peer in range(8)]

    def gather(result, local, *, group):
        assert group is queue.gloo_group and local == votes[rank]
        assert worker.committed == worker.verified == set() and req.output_ids == []
        calls.append("tp_vote")
        result[:] = votes

    monkeypatch.setattr(handoff, "entry", lambda rid: entry if rid == req.rid else pytest.fail("wrong request"))
    monkeypatch.setattr(torch.cuda, "Event", lambda: NS(
        record=lambda: calls.append("event_record"), synchronize=lambda: calls.append("event_complete")))
    monkeypatch.setattr(dist, "get_world_size", lambda candidate: 8 if candidate is group else 0)
    monkeypatch.setattr(dist, "all_gather_object", gather)

    def publish():
        first, logprob = handoff.commit(queue, dreq)
        req.output_ids.append(first)
        calls.append("native_publication")
        return first, logprob

    return NS(publish=publish, worker=worker, req=req, calls=calls)


@pytest.mark.parametrize("rank", range(8))
def test_one_rank_receipt_io_failure_votes_before_any_publication(monkeypatch, rank):
    state = fixture(monkeypatch, rank=rank, failing_rank=7)
    with pytest.raises(RuntimeError, match="did not agree across the eight ranks"):
        state.publish()
    expected = ["claim_completed_cpu_ticket", "restore", "event_record", "event_complete", "commit_prepared"]
    if rank == 7:
        expected.append("settle_cpu_ticket")
    assert state.calls == [*expected, "tp_vote"]
    assert not state.worker.committed and not state.worker.verified
    assert not state.req.output_ids


def test_receipt_written_before_successful_vote_and_native_publication(monkeypatch):
    state = fixture(monkeypatch, rank=4)
    assert state.publish() == (23, -0.125)
    assert state.calls == ["claim_completed_cpu_ticket", "restore", "event_record", "event_complete",
                           "commit_prepared", "tp_vote", "native_publication"]
    assert state.worker.committed == {"test-transport"}
    assert state.worker.verified == {"test-source"}
    assert state.req.output_ids == [23]
