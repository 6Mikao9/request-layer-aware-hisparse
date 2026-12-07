import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from .virtual_pd_dsa import export_prefill, import_preallocated


def pool():
    packed = [torch.arange(72, dtype=torch.uint8).view(3, 24)]
    return NS(start_layer=0, layer_num=1, page_size=4, index_page_size=2,
              index_head_dim=8, quant_block_size=8, index_kpool=2, kpool_use_compress=True,
              skip_topk_layers=[False], kv_lora_rank=2, qk_rope_head_dim=1, dtype=torch.bfloat16,
              kv_buffer=[torch.arange(36).view(12, 1, 3).to(torch.bfloat16)],
              index_k_with_scale_buffer=packed, get_index_k_with_scale_buffer=lambda layer: packed[layer],
              _compress_tail_k=[torch.arange(12).view(2, 2, 3)],
              _compress_tail_score=[torch.arange(4).view(2, 2)])


class Handoff(unittest.TestCase):
    def test_relocated_partial_page_and_ring(self):
        src, dst = pool(), pool()
        request = NS(origin_input_ids=[11, 12, 13], rid="request", kv=NS(req_pool_idx=0))
        source = NS(req_to_token=torch.tensor([[4, 5, 6]]))
        target = NS(mem_pool_device=dst, mem_pool_host=NS(layout="layer_first", kv_buffer=torch.zeros_like(torch.stack(src.kv_buffer))),
                    req_to_token_pool=NS(req_to_token=torch.tensor([[0, 0, 0], [8, 9, 10]])),
                    req_to_host_pool=torch.tensor([[0, 0, 0], [3, 7, 1]]),
                    req_to_host_pool_allocated_len=[0, 3])
        args = dict(model_revision="weights_sha", rank=0, tp_size=2, first_token=14)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rank0.pt"
            export_prefill(path, src, source, request, **args)
            request.kv.req_pool_idx = 1
            for changes in [dict(rank=1), dict(first_token=15), dict(model_revision="different")]:
                with self.assertRaises(ValueError):
                    import_preallocated(path, target, request, **(args | changes))
            self.assertFalse(target.mem_pool_host.kv_buffer.any())
            import_preallocated(path, target, request, **args)
            torch.testing.assert_close(target.mem_pool_host.kv_buffer[0, [3, 7, 1]], src.kv_buffer[0][[4, 5, 6]])
            packed = dst.index_k_with_scale_buffer[0]
            for cols in (slice(0, 8), slice(16, 20)):
                torch.testing.assert_close(packed[2, cols], packed[1, cols])
            torch.testing.assert_close(dst._compress_tail_k[0][1], src._compress_tail_k[0][0])
            torch.testing.assert_close(dst._compress_tail_score[0][1], src._compress_tail_score[0][0])

    def test_resident_decoder_restores_relocated_mla_and_index(self):
        from .virtual_pd_dsa import import_resident
        src, dst = pool(), pool()
        req = NS(origin_input_ids=[11,12,13], rid="resident", kv=NS(req_pool_idx=0))
        args = dict(model_revision="glm51", rank=3, tp_size=8, first_token=14)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"rank3.pt"
            export_prefill(path,src,NS(req_to_token=torch.tensor([[4,5,6]])),req,**args)
            dst.kv_buffer[0].zero_()
            import_resident(path,dst,NS(req_to_token=torch.tensor([[8,9,10]])),req,**args)
            torch.testing.assert_close(dst.kv_buffer[0][8:11],src.kv_buffer[0][4:7])
            torch.testing.assert_close(dst.index_k_with_scale_buffer[0][2,:8],src.index_k_with_scale_buffer[0][1,:8])


class WorkerPath(unittest.TestCase):
    def test_two_rank_export_restore_and_failure_before_native_commit(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import ContextVar
        import json
        import os
        import sys
        from threading import Barrier
        from unittest.mock import patch
        from . import virtual_pd_dsa_worker as worker

        rank_var = ContextVar("rank")
        parallel = lambda: NS(tp_rank=rank_var.get(), tp_size=2, dp_size=1, pp_size=1, dcp_size=1)
        ranks = [None, None]
        barrier = Barrier(2, timeout=5)

        def gather(dest, value, group):
            ranks[rank_var.get()] = value
            barrier.wait()
            dest[:] = ranks
            barrier.wait()

        commits = []
        class P:
            def send_kv_chunk(self, req, last_chunk=False, end_idx=None):
                pass
        class D:
            def _commit_transfer_to_req(self, req):
                commits.append(decoder._generate_fake_prefill_handoff_output_id(req.req))

        mod = NS(get_parallel=parallel, SchedulerDisaggregationPrefillMixin=P, is_health_check_req=lambda req: False)
        worker.install_prefill(mod)
        decoder = NS(DecodeTransferQueue=D, is_health_check_req=lambda req: False,
                     _generate_fake_prefill_handoff_output_id=lambda req: -1)
        worker.install_decode(decoder)

        def run(rank, receive):
            rank_var.set(rank)
            obj = P()
            req = NS(origin_input_ids=[4, 5, 6], rid="req", kv=NS(req_pool_idx=0),
                     output_ids=[7], extend_end=3, return_sampling_mask=False, return_logprob=False,
                     bootstrap_host="2.2.2.2", cached_tokens=0, cached_tokens_device=0,
                     cached_tokens_host=0, cached_tokens_storage=0)
            obj.spec_algorithm = NS(is_none=lambda: True)
            obj.kv_checksum_computer = None
            obj.tp_cpu_group = object()
            obj.req_to_token_pool = NS(req_to_token=torch.tensor([[4, 5, 6]]))
            model_pool = pool()
            obj.token_to_kv_pool_allocator = NS(get_kvcache=lambda: model_pool)
            if not receive:
                return obj.send_kv_chunk(req, last_chunk=True)
            obj.hisparse_coordinator = NS(mem_pool_device=model_pool, req_to_token_pool=obj.req_to_token_pool,
                mem_pool_host=NS(layout="layer_first", kv_buffer=torch.zeros_like(torch.stack(model_pool.kv_buffer))),
                req_to_host_pool=torch.tensor([[0, 1, 2]]), req_to_host_pool_allocated_len=[3])
            if receive == "resident":
                obj.hisparse_coordinator = None
                model_pool.kv_buffer[0].zero_()
            queue = D()
            queue.scheduler = obj
            queue.metadata_buffers = NS(output_ids=torch.zeros(1, 1), cached_tokens=torch.zeros(1, 16))
            queue._commit_transfer_to_req(NS(req=req, metadata_buffer_index=0, is_rebootstrap=False))

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, GLM_DSA_HANDOFF_ROOT=folder,
                GLM_DSA_HANDOFF_REVISION="rev"), patch.dict(sys.modules, {"sglang.srt.disaggregation.prefill": mod}),                 patch.object(worker.dist, "all_gather_object", gather), ThreadPoolExecutor(2) as threads:
            for receive in (False, True, "resident"):
                list(threads.map(lambda rank: run(rank, receive), [0, 1]))
            self.assertEqual(commits, [7, 7, 7, 7])
            manifest = next(Path(folder).glob("*.json"))
            rows = json.loads(manifest.read_text())
            for index in (4, 7):
                bad = json.loads(json.dumps(rows))
                bad[1]["identity"][index] = "different"
                manifest.write_text(json.dumps(bad))
                outcomes = [threads.submit(run, rank, True) for rank in (0, 1)]
                for outcome in outcomes:
                    with self.assertRaises(RuntimeError):
                        outcome.result()
            self.assertEqual(commits, [7, 7, 7, 7])
