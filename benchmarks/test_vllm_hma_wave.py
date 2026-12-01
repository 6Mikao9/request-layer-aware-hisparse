import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest

import numpy as np
from benchmarks.vllm_hma_ssd import Identity, capture,region_keys
from benchmarks.vllm_hma_wave import (CompactCleanGraph, compact_graph_evidence,
                                     validate_swap_plan_receipts, verify,
                                     verify_minimax_tp4_capture, wave_context_length)
from benchmarks.vllm_hma_geometry import MINIMAX
from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_hma_wave_overlay import allocate_wave_slots


def worker_functions():
    path=Path(__file__).with_name("vllm_hma_wave_connector.py")
    tree=ast.parse(path.read_bytes())
    defs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ("locations","transfer")]
    connector=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="MiniMaxSSDWaveConnector")
    defs+= [x for x in connector.body if isinstance(x,ast.FunctionDef) and x.name in
            ("get_transfer_results","get_num_new_matched_tokens","update_state_after_alloc")]
    env=dict(MINIMAX=MINIMAX,np=np,json=json,asdict=asdict,hashlib=hashlib,region_keys=region_keys,
             ids_hash=ids_hash,KVConnectorTransferResults=lambda:N(finished_recving=set(),failed_recving=set()))
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),"exec"),env)
    return env


class Wave(unittest.TestCase):
    def test_minimax_tp4_keeps_distinct_rank_payloads_and_sealed_receipts(self):
        ident=Identity(*(["a"*64]*4),3,41,4)
        job=asdict(ident)
        proof=dict(tp=4,input_sha256=ident.input_ids_sha256,first_token=41,rank_regions=120)
        data=np.arange(10,dtype=np.uint8).reshape(5,2)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            hashes=[]
            transfer=worker_functions()["transfer"]
            for rank in range(4):
                src=data + 16*rank
                capture(root,ident,rank,{key:(src,[1,2,3]) for key in region_keys()})
                receipt=root/f"rank-{rank}/receipt.json"
                hashes.append(hashlib.sha256(receipt.read_bytes()).hexdigest())
                slots=np.arange(3,dtype=np.int64)
                regions={key:(np.zeros((3,2),np.uint8),slots) for key in region_keys()}
                hosts={layer:(np.zeros((3,2),np.uint8),slots,False) for layer in range(60)}
                transfer(receipt.parent,ident,regions,hosts,rank,False)
                transfer(receipt.parent,ident,regions,hosts,rank,True)
                np.testing.assert_array_equal(hosts[59][0],src[1:4])
                with self.assertRaisesRegex(ValueError,"source identity"):
                    transfer(receipt.parent,ident,regions,hosts,(rank+1)%4,False)
            ref=dict(rank_receipt_sha256=hashes)
            args=(root,job,proof,ref,ident.input_ids_sha256,3,MINIMAX)
            verify_minimax_tp4_capture(*args)
            with self.assertRaisesRegex(ValueError,"same-TP native"):
                verify_minimax_tp4_capture(root,job,dict(proof,tp=8),*args[3:])
            with self.assertRaisesRegex(ValueError,"sealed rank receipts"):
                verify_minimax_tp4_capture(*args[:3],dict(rank_receipt_sha256=hashes[::-1]),*args[4:])

    def test_worker_dense_index_sparse_resident_and_complete_host(self):
        functions=worker_functions()
        ident=Identity(*(["a"*64]*4),3,41)
        src=np.arange(10,dtype=np.uint8).reshape(5,2)
        slots=functions["locations"]([0,2],2,3,2,12,True)
        self.assertEqual(slots.tolist(),[-1,-1,4])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            capture(root,ident,0,{key:(src,[1,2,3]) for key in region_keys()})
            full=np.asarray([6,7,8])
            regions={k:(np.zeros((12,2),np.uint8),slots if k[0]=="main" else full) for k in region_keys()}
            hosts={i:(np.zeros((12,2),np.uint8),full,False) for i in range(60)}
            args=(root/"rank-0",ident,regions,hosts,0)
            functions["transfer"](*args,False)
            functions["transfer"](*args,True)
            np.testing.assert_array_equal(hosts[59][0][full],src[[1,2,3]])
            np.testing.assert_array_equal(regions["main",59][0][4],src[3])
            hosts[0][0][6]=0
            with self.assertRaisesRegex(ValueError,"host backing"):
                functions["transfer"](*args,True)

    def test_wave_withholds_partial_success_and_reports_failure(self):
        result=worker_functions()["get_transfer_results"]
        state=N(entries=["a","b"],ready={"a"},failed=set())
        self.assertFalse(result(state,set()).finished_recving)
        state.ready.add("b")
        self.assertEqual(result(state,set()).finished_recving,{"a","b"})
        self.assertFalse(result(state,set()).finished_recving)
        state.failed={"b"}
        self.assertEqual(result(state,set()).failed_recving,{"b"})
        state.staged_admission=True
        state.ready={"a"}
        self.assertEqual(result(state,set()).finished_recving,{"a"})
        self.assertFalse(state.ready)

    def test_native_auto_selects_resident_or_host_fallback_and_diagnostic_forces_host(self):
        methods=worker_functions()
        key=ids_hash([1,2,3])
        for policy,automatic_host in (("auto",False),("auto",True),("host-diagnostic",True)):
            state=N(entries={key:(None,N(first_token=4,input_ids_sha256=key,prompt_tokens=3))},
                    assigned={},pending=[],resident_v4=False,import_placement=policy)
            request=N(prompt_token_ids=[1,2,3,4],request_id="r",hisparse_host_import_pending=False)
            self.assertEqual(methods["get_num_new_matched_tokens"](state,request,0),(3,True))
            self.assertEqual(request.hisparse_host_import,policy=="host-diagnostic")
            self.assertEqual(request._ssd_wave_auto_import,policy=="auto")
            request.hisparse_host_import=automatic_host
            request.hisparse_host_import_pending=automatic_host
            methods["update_state_after_alloc"](state,request,N(get_block_ids=lambda:[5]),3)
            self.assertEqual(state.pending,[("r",key,[5],"native-host" if automatic_host else "native-resident")])
            request.hisparse_host_import_pending=not automatic_host
            with self.assertRaisesRegex(ValueError,"native SSD import allocation"):
                methods["update_state_after_alloc"](state,request,N(get_block_ids=lambda:[5]),3)
        state.staged_admission=True
        state.import_placement="auto"
        methods["get_num_new_matched_tokens"](state,request,0)
        self.assertFalse(request._ssd_wave_auto_import or request.hisparse_host_import)
        self.assertEqual(request._ssd_staged_input_sha256,key)

    def test_auto_allocation_guard_rejects_reclaim_or_no_capacity_and_restores_native_method(self):
        class Coordinator:
            block_pool_id=2

            def reclaim_resident_blocks(self,pool,shortage):
                return (pool,shortage)

        coordinator=Coordinator()
        request=N(_ssd_wave_auto_import=True)

        def native_allocate(req,action):
            if action=="fallback":
                req.hisparse_host_import=True
                return ["host", "resident-tail"]
            if action=="no-capacity":
                return None
            return coordinator.reclaim_resident_blocks(2,1)

        manager=N(hisparse_coordinator=coordinator,allocate_slots=native_allocate)
        self.assertEqual(allocate_wave_slots(manager,request,True,"fallback"),["host","resident-tail"])
        with self.assertRaisesRegex(ValueError,"unverified resident"):
            allocate_wave_slots(manager,request,True,"reclaim")
        with self.assertRaisesRegex(ValueError,"does not fit"):
            allocate_wave_slots(manager,request,True,"no-capacity")
        self.assertEqual(coordinator.reclaim_resident_blocks(2,1),(2,1))
        self.assertEqual(allocate_wave_slots(manager,request,False,"reclaim"),(2,1))

    def test_import_placement_receipts_distinguish_auto_mixed_and_legacy(self):
        wave=[dict(sha="a",length=12,first=2,import_placement="auto"),
              dict(sha="b",length=14,first=3,import_placement="auto")]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rank in range(4):
                for e,path,host_rows in zip(wave,("native-resident","native-host"),(0,10)):
                    (root/f"import-{e['sha']}-{rank}.json").write_text(json.dumps(dict(
                        rank=rank,key=e["sha"],first=e["first"],tokens=e["length"],cache_mode="hybrid",
                        host_only_layer_rows=host_rows,ok=True,world_size=4,import_placement="auto",placement_path=path,
                        native_hisparse_enabled=True)))
            result=verify(root,wave,clean=True,tp=4)
            self.assertEqual(result["import_placement_paths"],{"native-resident":1,"native-host":1})
            self.assertTrue(result["native_hisparse_enabled"])
            legacy=[{key:value for key,value in e.items() if key!="import_placement"} for e in wave]
            self.assertEqual(verify(root,legacy,clean=True,tp=4)["import_placement"],"legacy-unrecorded")
            with self.assertRaisesRegex(ValueError,"import placement"):
                verify(root,[dict(e,import_placement="host-diagnostic") for e in wave],clean=True,tp=4)
            staged=[dict(e,staged_admission=True) for e in wave]
            with self.assertRaisesRegex(ValueError,"staged admission identity"):
                verify(root,staged,clean=True,tp=4)
            for file in root.glob("import-*.json"):
                file.write_text(json.dumps(dict(json.loads(file.read_bytes()),staged_admission=True)))
            for rank in range(4):
                (root/f"clean-decode-{rank}.json").write_text(json.dumps(dict(
                    rank=rank,startup_steps_excluded=rank,steps=[[ordinal,2,ordinal!=1] for ordinal in range(1,513)])))
            snapshot=dict(event="prompt_placement",before_decode_ordinal=1,
                          decode_barrier_released=True,verified=2,initial_native_host=1,
                          initial_native_resident=1,placement=dict(requests=2,host_only_manager_pages=1))
            events=root/"staged-admission.jsonl"
            events.write_text(json.dumps(snapshot))
            with self.assertRaisesRegex(ValueError,"prompt-placement evidence"):
                verify(root,staged,clean=True,tp=4)
            terminal=dict(event="trace_complete",scheduled_decode_ordinals=512,pending_native_work=False,
                          request_status_counts={"RUNNING":2},verified=2,
                          after_native_output=dict(requests_remaining=0,pending_native_work=False))
            events.write_text("\n".join(map(json.dumps,(snapshot,terminal))))
            evidence=verify(root,staged,clean=True,tp=4)
            self.assertEqual(evidence["auto_import_guard"]["main_pool_reclaim_during_async_import"],
                             "verified-pages-only")
            self.assertEqual(evidence["staged_admission"]["prompt_placement_snapshots"],[snapshot])
            self.assertEqual(evidence["staged_admission"]["trace_complete"],terminal)
            self.assertEqual(evidence["full_batch_graph_steps_per_rank"],511)
            self.assertEqual(evidence["measured_graph_steps_per_rank"],256)
            self.assertEqual(evidence["steady_graph_steps_after_32_per_rank"],[480]*4)

    def test_compact_clean_observes_real_ordinals_and_allows_first_eager_step(self):
        state=N(req_id_to_index={"a":1,"b":0},prompt_len=N(np=[201,101]))
        observer=CompactCleanGraph(2)
        self.assertFalse(observer.observe(state,{"probe":0},[2],[],{}))
        repaired={"a":100,"b":200}
        for ordinal in range(1,513):
            self.assertEqual(observer.observe(state,{"a":99+ordinal,"b":199+ordinal},
                                                 [1,1],[] if ordinal==1 else [2],repaired),ordinal==512)
        receipt=dict(rank=0,steps=observer.steps,startup_steps_excluded=observer.startup)
        self.assertEqual(compact_graph_evidence(receipt,0,2,32,256),(511,480))
        self.assertNotIn("probe",json.dumps(receipt))
        observer.steps[32][2]=False
        with self.assertRaisesRegex(ValueError,"measured window"):
            compact_graph_evidence(receipt,0,2,32,256)
        for progress,counts,buckets,message in (
            ({"a":100},[1],[1],"partial"),
            ({"a":100,"b":201},[1,1],[2],"advance"),
            ({"a":100,"b":200},[1,1],[4],"bucket"),
        ):
            with self.assertRaisesRegex(ValueError,message):
                CompactCleanGraph(2).observe(state,progress,counts,buckets,repaired)

    def test_fixed_context_applies_to_all_wave_sizes_and_covers_boundary_growth(self):
        short=[{"length":8409}]
        long=short+[{"length":12191}]
        self.assertEqual(wave_context_length(short,512),8922)
        self.assertEqual(wave_context_length(short,512,12928),12928)
        self.assertEqual(wave_context_length(long,512,12928),12928)
        self.assertEqual(wave_context_length(long,512,12704),12704)
        with self.assertRaisesRegex(ValueError,"at least 12704"):
            wave_context_length(long,512,12703)

    def test_full_graph_evidence_and_no_prefill(self):
        wave=[dict(sha="a",length=127,first=2),dict(sha="b",length=129,first=3)]
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for rank in range(8):
                for e in wave:
                    (root/f"import-{e['sha']}-{rank}.json").write_text(json.dumps(
                        dict(rank=rank,key=e["sha"],first=e["first"],tokens=e["length"],host_only_layer_rows=0,ok=True)))
                (root/f"graph-{rank}.jsonl").write_text(json.dumps(dict(progress={"a":127,"b":129},counts=[1,1],buckets=[2])))
            self.assertEqual(verify(root,wave)["rank_imports"],16)
            with self.assertRaisesRegex(ValueError,"actual TP4"):
                verify(root,wave,tp=4)
            for rank in range(4):
                for path in root.glob(f"import-*-{rank}.json"):
                    path.write_text(json.dumps(dict(json.loads(path.read_bytes()),world_size=4)))
            self.assertEqual(verify(root,wave,tp=4)["rank_imports"],8)
            prefix=dict(progress={"startup":0},counts=[2],buckets=[])
            real=dict(progress={"a":127,"b":129},counts=[1,1],buckets=[2])
            for rank in range(8):
                (root/f"graph-{rank}.jsonl").write_text("\n".join(map(json.dumps,[prefix,real])))
            result=verify(root,wave)
            self.assertEqual(result["startup_steps_excluded_per_rank"],[1]*8)
            self.assertEqual(result["pure_decode_steps_per_rank"],[1]*8)
            (root/"graph-3.jsonl").write_text("\n".join(map(json.dumps,[prefix,real,prefix])))
            with self.assertRaisesRegex(ValueError,"prefill"): verify(root,wave)
            (root/"graph-3.jsonl").write_text(json.dumps(dict(progress={"a":0,"b":129},counts=[127,1],buckets=[2])))
            with self.assertRaisesRegex(ValueError,"prefill"): verify(root,wave)

    def test_swap_plan_postprocessor_validates_numeric_and_legacy_protocols(self):
        def make_numeric(rank,dispatch,ordinal,buckets,mode,snap_mode,local_ok=True):
            return dict(
                schema="minimax-compact-swap-plan-v1",timing_qualified=False,
                rank=rank,dispatch=dispatch,actual_batch=31,min_d=ordinal,max_d=ordinal,
                graph_buckets=buckets,local_ok=local_ok,error_type=None,
                indexer_numeric=dict(
                    schema="minimax-indexer-numerics-v2",timing_qualified=False,
                    rank=rank,ordinal=ordinal,actual_batch=31,
                    execution_mode=mode,graph_bucket=buckets[0] if buckets else None,
                    score_snapshot_modes={"0":snap_mode,"15":snap_mode,"30":snap_mode},
                ),
            )
        valid=[make_numeric(r,1,1,[],"no_full_graph_replay_observed","eager") for r in range(4)]+[
            make_numeric(r,2,2,[31],"full_graph_replay","graph_capture") for r in range(4)]
        protocol,summary=validate_swap_plan_receipts(valid,4,31)
        self.assertEqual(protocol,"indexer-numeric-v2")
        self.assertEqual(len(summary),8)
        self.assertTrue(any(row["indexer_execution_mode"]=="full_graph_replay" for row in summary))
        # Missing a rank fails
        with self.assertRaisesRegex(ValueError,"incomplete swap plan"):
            validate_swap_plan_receipts(valid[:-1],4,31)
        # Missing full graph replay fails
        no_graph=[make_numeric(r,1,1,[],"no_full_graph_replay_observed","eager") for r in range(4)]+[
            make_numeric(r,2,2,[],"no_full_graph_replay_observed","eager") for r in range(4)]
        with self.assertRaisesRegex(ValueError,"incomplete swap plan"):
            validate_swap_plan_receipts(no_graph,4,31)
        # Failing local_ok fails
        bad_ok=list(valid[:-1])+[make_numeric(3,2,2,[31],"full_graph_replay","graph_capture",local_ok=False)]
        with self.assertRaisesRegex(ValueError,"incomplete swap plan"):
            validate_swap_plan_receipts(bad_ok,4,31)
        # Legacy swap-plan protocol still requires dispatches 96 and 128 across all ranks
        legacy=[dict(rank=r,dispatch=d,actual_batch=31,local_ok=True,error_type=None,timing_qualified=False)
                for d in (96,128) for r in range(4)]
        protocol_l,summary_l=validate_swap_plan_receipts(legacy,4,31)
        self.assertEqual(protocol_l,"swap-plan-v1")
        self.assertEqual(len(summary_l),8)
        with self.assertRaisesRegex(ValueError,"incomplete swap plan"):
            validate_swap_plan_receipts(legacy[:4],4,31)
