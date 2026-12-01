from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from benchmarks.vllm_hma_wave_timing import recover_timing, stream_wave, validate_profile, paired


class Timing(unittest.TestCase):
    def test_token_frontiers_and_coalesced_or_truncated_refusal(self):
        refs=[[0,1,2,3,4,5],[7,1,2,3,4,5]]
        def wire(merge=False):
            events=[]
            for token in range(1,6):
                if merge and token==3: continue
                for i in range(2):
                    ids=[token,token+1] if merge and token==2 else [token]
                    events.append(b"data: "+json.dumps(dict(choices=[dict(index=i,token_ids=ids,
                        finish_reason="length" if token==5 else None)])).encode()+b"\n")
            return BytesIO(b"".join(events)+b"data: [DONE]\n")
        def call(merge=False):
            ticks=iter(range(0,10000000,100000))
            return stream_wave("http://local",{},refs,1,2,open_request=lambda *a,**k:wire(merge),
                               clock=lambda:next(ticks))
        result=call()
        self.assertEqual((result["batch"],result["observed_tokens"]),(2,4))
        self.assertAlmostEqual(result["client_decode_tokens_s"],10000)
        merged=call(True)
        self.assertIsNone(merged["client_cadence"]["wave_tpot_p95_ms"])
        self.assertGreater(merged["client_decode_tokens_s"],0)
        self.assertEqual(merged["client_cadence"]["measured_coalesced_updates"],2)
        rows=merged["per_request"]
        checks=merged["output_comparison"]["per_request"]
        self.assertEqual(recover_timing(rows,checks,refs,1,2),merged)
        with self.assertRaisesRegex(ValueError,"completed stream check receipt"):
            recover_timing(rows,[],refs,1,2)

    def test_opt_in_suffix_difference_preserves_output_and_length_checks(self):
        def run(tokens, allow, saved, finish="length"):
            events = [
                b"data: " + json.dumps(dict(choices=[dict(
                    index=0, token_ids=[token], finish_reason=finish if i == len(tokens)-1 else None,
                )])).encode() + b"\n"
                for i, token in enumerate(tokens)
            ]
            wire = BytesIO(b"".join(events) + b"data: [DONE]\n")
            ticks = iter(range(0, 100, 10))
            return stream_wave("http://local", {}, [[9, 1, 2, 3]], 1, 2,
                               allow_output_differences=allow, save_outputs=saved.extend,
                               open_request=lambda *a, **k: wire, clock=lambda: next(ticks))

        saved = []
        with self.assertRaisesRegex(ValueError, "suffix or finish differs"):
            run([1, 99, 3], False, saved)
        self.assertEqual(saved[0]["tokens"], [1, 99, 3])
        comparison = run([1, 99, 3], True, [])["output_comparison"]
        self.assertFalse(comparison["exact_match"])
        self.assertEqual(comparison["divergent_requests"], 1)
        self.assertEqual(comparison["first_differing_ordinal"], 2)
        for tokens, finish in [([1, 99], "length"), ([1, 99, 3], "error")]:
            with self.assertRaisesRegex(ValueError, "suffix or finish differs"):
                run(tokens, True, [], finish)

    def test_each_rank_actual_B_every_ordinal_and_pair_identity(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rank in range(8):
                for req in ("a","b"):
                    (root/f"import-{req}-{rank}.json").write_text('{"tokens":10}')
                steps=[dict(progress={"a":10+i,"b":10+i},counts=[1,1],buckets=[2]) for i in range(5)]
                (root/f"graph-{rank}.jsonl").write_text("\n".join(map(json.dumps,steps)))
            validate_profile(root,[{},{}],2,2)
            validate_profile(root,[{},{}],2,2,tp=4)
            (root/"import-b-3.json").unlink()
            with self.assertRaisesRegex(ValueError,"all-rank"):
                validate_profile(root,[{},{}],2,2,tp=4)
            (root/"import-b-3.json").write_text('{"tokens":10}')
            steps[2]["buckets"]=[4]
            (root/"graph-7.jsonl").write_text("\n".join(map(json.dumps,steps)))
            with self.assertRaisesRegex(ValueError,"full graph"): validate_profile(root,[{},{}],2,2)
        with self.assertRaisesRegex(ValueError,"differs"):
            paired(dict(mode="clean",pair_sha256="a"),dict(mode="profiled",pair_sha256="b"))
        with self.assertRaisesRegex(ValueError,"matched TP"):
            paired(dict(mode="clean",pair_sha256="a",timing={"batch":2},evidence={"tp":4,"rank_imports":8}),
                   dict(mode="profiled",pair_sha256="a",timing={"batch":2},evidence={"tp":8,"rank_imports":16}))

    def test_only_disjoint_startup_before_imported_wave_is_excluded(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            startup=dict(progress={"probe":0},counts=[2],buckets=[])
            native=[dict(progress={"a":10+i,"b":20+i},counts=[1,1],buckets=[2]) for i in range(5)]
            for rank in range(4):
                (root/f"import-a-{rank}.json").write_text('{"tokens":10}')
                (root/f"import-b-{rank}.json").write_text('{"tokens":20}')
                (root/f"graph-{rank}.jsonl").write_text("\n".join(map(json.dumps,[startup]*rank+native)))
            self.assertEqual(validate_profile(root,[{},{}],2,2,tp=4)["startup_steps_excluded_per_rank"],[0,1,2,3])
            for rank in range(4):
                initial_eager=dict(native[0],buckets=[])
                (root/f"graph-{rank}.jsonl").write_text("\n".join(map(json.dumps,[startup,initial_eager,*native[1:]])))
            profile=validate_profile(root,[{},{}],2,2,tp=4)
            self.assertEqual(profile["eager_warmup_steps_per_rank"],[1]*4)
            self.assertEqual(profile["eager_tail_steps_per_rank"],[0]*4)
            bad_rows=[
                ([dict(progress={"probe":0,"a":10},counts=[1,1],buckets=[2]),*native],"foreign"),
                ([*native,startup],"foreign"),
                ([native[0],startup,*native[1:]],"foreign"),
                ([native[0],*native[2:]],"interruption"),
                ([dict(progress={"a":10},counts=[1],buckets=[1]),*native[1:]],"partial"),
                ([dict(progress={"a":10,"b":21},counts=[1,1],buckets=[2]),*native[1:]],"skew"),
                ([native[0],dict(native[1],buckets=[]),*native[2:]],"non-full graph"),
            ]
            for rows,message in bad_rows:
                (root/"graph-3.jsonl").write_text("\n".join(map(json.dumps,rows)))
                with self.assertRaisesRegex(ValueError,message):
                    validate_profile(root,[{},{}],2,2,tp=4)

    def test_launch_config_requires_matching_resolved_values_on_all_ranks(self):
        from benchmarks.vllm_hma_wave import runtime_evidence
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg=dict(async_scheduling=True,max_concurrent_batches=2,num_lookahead_tokens=0,cudagraph_mode="FULL")
            for rank in range(8):
                (root/f"runtime-{rank}.json").write_text(json.dumps(dict(rank=rank,config=cfg)))
            self.assertTrue(runtime_evidence(root)["async_scheduling"])
            (root/"runtime-7.json").write_text(json.dumps(dict(rank=7,config=dict(cfg,async_scheduling=False))))
            with self.assertRaises(ValueError): runtime_evidence(root)

    def test_nvtx_ordinal_uses_each_original_prefix_and_actual_unpadded_wave(self):
        from benchmarks.vllm_hma_wave import pure_decode_ordinal
        from types import SimpleNamespace as N
        state=N(req_id_to_index={"a":1,"b":0},prompt_len=N(np=[101,51]))
        self.assertEqual(pure_decode_ordinal(state,{"a":50,"b":100},[1,1],2,2),1)
        self.assertEqual(pure_decode_ordinal(state,{"a":97,"b":147},[1,1],2,2),48)
        for progress,counts,bucket in [({"a":50},[1],2),({"a":50,"b":101},[1,1],2),
                                      ({"a":50,"b":100},[1,2],2),({"a":50,"b":100},[1,1],4)]:
            self.assertIsNone(pure_decode_ordinal(state,progress,counts,bucket,2))
