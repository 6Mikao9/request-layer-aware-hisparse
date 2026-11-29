import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from benchmarks.native_pressure import cohort, score


class Pressure(unittest.TestCase):
    def test_above_eight_and_real_decode_only(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            source = p/"input"
            source.write_text((json.dumps({"input_ids":[1,2]})+"\n")*40)
            limit = dict(logical_token_slots=2000, page_size=8, context_length=64, max_running_requests=32)
            self.assertEqual(len(cohort(source,[limit,limit],32)),32)
            for rank in range(8):
                (p/f"rank-{rank}.jsonl").write_text("\n".join(json.dumps([i*100,i*100+1,32,i>1,1])
                                                          for i in range(5)))
            r = score(p,dict(start_ns=0,end_ns=500,requests=32))
            self.assertEqual((r["actual_batch"],r["intervals"]),(32,2))

    def test_capacity_readback_and_replacing_r29_concurrency(self):
        from benchmarks.pressure_capacity import collect
        from benchmarks.pressure_service import set_option
        cmd = ["vllm", "serve", "--max-num-seqs=1"]
        set_option(cmd, ["--max-num-seqs"], "48")
        self.assertEqual(cmd[-1], "--max-num-seqs=48")
        limit = collect(dict(engine="vllm", requested_batch=48),dict(data=[dict(max_model_len=131072)]),
                        "GPU KV cache size: 2,300,000 tokens", 64, 2300000)
        self.assertEqual(limit["logical_token_slots"], 2300000)
        self.assertEqual(limit["max_running_requests"],48)

    def test_r29_full_graph_and_missing_hybrid_evidence(self):
        from benchmarks.pressure_capacity import collect
        from benchmarks.pressure_service import graph_options, pop_option
        cmd = ["vllm", "serve", "--compilation-config",
               json.dumps({"cudagraph_capture_sizes":[1],"cudagraph_mode":"FULL_DECODE_ONLY"}),
               "--additional-config", json.dumps({"top_k_groups":16,"hot":4096}), "--max-total-tokens=32768"]
        self.assertEqual(pop_option(cmd, {"--max-total-tokens"}), "32768")
        self.assertEqual(graph_options(cmd,"vllm",53)[-1],53)
        self.assertEqual(json.loads(cmd[-1])["max_cudagraph_capture_size"],53)
        sgl = ["--cuda-graph-config", json.dumps({"decode":{"bs":[1]}})]
        graph_options(sgl,"sglang",48)
        self.assertEqual(json.loads(sgl[-1])["decode"]["bs"][-1],48)
        with self.assertRaisesRegex(ValueError,"logical allocator"):
            collect({"engine":"vllm"}, {}, "GPU KV cache size: 2,300,000 tokens", 64)

    def test_v2_native_prefill_boundary_and_breakable_fallback(self):
        from types import SimpleNamespace as N
        from benchmarks.pressure_probe.pressure_worker import vllm_batch
        worker = N(req_states=N(req_id_to_index={"a":0},prefill_len=N(np=[201])))
        cached = N(req_ids=["a"],num_computed_tokens=[200],resumed_req_ids=set())
        batch = N(num_scheduled_tokens={"a":1},scheduled_cached_reqs=cached,scheduled_new_reqs=[])
        self.assertEqual(vllm_batch(worker,batch,True),(1,False))
        cached.num_computed_tokens[0] = 201
        self.assertEqual(vllm_batch(worker,batch,True),(1,True))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(8):
                (root/f"rank-{rank}.jsonl").write_text("\n".join(json.dumps(
                    [i*10,i*10+1,48,True,0,dict(full=0,breakable=1,segments=3,bucket=0)]) for i in range(4)))
            with self.assertRaisesRegex(ValueError,"no consecutive"):
                score(root,dict(start_ns=0,end_ns=100,requests=48),2)
