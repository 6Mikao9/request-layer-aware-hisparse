"""CPU exercise of the frozen TP4 restore code and the final resident-role overlay."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace as NS
import unittest

import pytest
import torch
from benchmarks.minimax_resident import destination
from benchmarks.virtual_pd_minimax_b8 import enable_overlap, enable_resident, repair_wave


def test_explicit_resident_projection_and_frozen_spawn(tmp_path,monkeypatch):
    import multiprocessing
    from benchmarks import minimax_resident as resident
    from benchmarks.minimax_kv_budget import ENV, RECORD_ENV

    extension=tmp_path/"projection.so"
    extension.write_bytes(b"extension")
    seen=[]
    monkeypatch.delenv(resident.PROJECTION_SPAWN_ENV,raising=False)
    monkeypatch.delenv(RECORD_ENV, raising=False)
    monkeypatch.setenv(ENV, "43352326144")
    monkeypatch.setenv("HISPARSE_MINIMAX_SM80_MARLIN","1")
    monkeypatch.setattr(multiprocessing,"get_start_method",lambda **kwargs:"spawn")

    def capture_then_stop(path):
        seen.append((path,os.environ[resident.PROJECTION_SPAWN_ENV]))
        raise RuntimeError("stop before server initialization")

    monkeypatch.setattr(resident,"install_projection",capture_then_stop)
    with pytest.raises(RuntimeError,match="stop before server"):
        resident.main(["--model-path","pinned-model"])
    assert seen[-1][0] is None
    with pytest.raises(RuntimeError,match="stop before server"):
        resident.main([resident.MARLIN_FLAG,str(extension),"--model-path","pinned-model"])
    selected,frozen=seen[-1]
    assert selected==str(extension.resolve())
    assert json.loads(frozen)["kv_budget"] == {"mode": "fixed", "target_bytes": 43352326144}
    assert resident.PROJECTION_SPAWN_ENV not in os.environ
    monkeypatch.setenv(resident.PROJECTION_SPAWN_ENV,frozen)
    with pytest.raises(ValueError,match="ambient"):
        resident.main(["--model-path","pinned-model"])
    monkeypatch.setattr(resident,"install_projection",lambda path:seen.append(path))
    resident.install_spawned_projection()
    assert seen[-1]==selected
    with monkeypatch.context() as changed:
        changed.delenv(ENV)
        with pytest.raises(ValueError, match="worker KV budget differs"):
            resident.install_spawned_projection()
    extension.write_bytes(b"different extension")
    with pytest.raises(ValueError,match="frozen"):
        resident.install_spawned_projection()


def test_resident_installs_exclusive_kv_budget_mode(monkeypatch, caplog, tmp_path):
    from benchmarks import minimax_kv_budget as budget, minimax_resident as resident
    from runtime.compat import minimax_sm80_marlin_install

    calls = []
    extension = str(tmp_path / "projection.so")
    monkeypatch.delenv(budget.ENV, raising=False)
    monkeypatch.delenv(budget.RECORD_ENV, raising=False)
    monkeypatch.delenv("HISPARSE_MODEL_STORAGE_DIR", raising=False)
    monkeypatch.delenv("MM_TP8_NATIVE_CAPTURE", raising=False)
    monkeypatch.setattr(minimax_sm80_marlin_install, "install", lambda path: None)
    monkeypatch.setattr(budget, "install", calls.append)
    monkeypatch.setattr(budget, "install_record_only", lambda: calls.append("record"))
    resident.install_projection(extension)
    assert calls == []
    monkeypatch.setenv(budget.RECORD_ENV, "1")
    resident.install_projection(extension)
    assert calls == ["record"]
    monkeypatch.setenv(budget.ENV, "43352326144")
    with pytest.raises(ValueError, match="conflicts"):
        resident.install_projection(extension)
    monkeypatch.setenv(budget.RECORD_ENV, "0")
    with caplog.at_level("INFO"):
        resident.install_projection(extension)
    assert calls == ["record", 43352326144]
    assert 'minimax_resident_kv_budget_request {"mode": "fixed", "target_bytes": 43352326144}' in caplog.text
    monkeypatch.setenv(budget.ENV, "0")
    with pytest.raises(ValueError, match="positive decimal"):
        resident.install_projection(extension)


def test_resident_marlin_projection_checks_source_before_install(tmp_path,monkeypatch):
    from benchmarks import minimax_resident as resident
    from runtime import launch
    from runtime.compat import minimax_sm80_marlin_install

    extension=tmp_path/"projection.so"
    extension.write_bytes(b"extension")
    called=[]
    monkeypatch.setattr(minimax_sm80_marlin_install,"install",called.append)
    resident.install_projection(str(extension))
    assert called==[str(extension)]
    monkeypatch.setattr(launch,"SM80_MARLIN_SHA256","0"*64)
    with pytest.raises(ValueError,match="projection source"):
        resident.install_projection(str(extension))
    assert called==[str(extension)]


@unittest.skipUnless(os.environ.get("MINIMAX_RELEASE_INSPECTION"), "requires frozen B8 source")
class ResidentImport(unittest.TestCase):
    def test_partial_page_and_native_getters(self):
        release = Path(os.environ["MINIMAX_RELEASE_INSPECTION"])
        consumer = release/"tp8_file_consumer_v1/overlay"
        spec = importlib.util.spec_from_file_location("original_handoff", consumer/"file_handoff.py")
        handoff = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(handoff)
        n, layers = 129, 60
        k = [torch.zeros(513,1,128,dtype=torch.bfloat16) for _ in range(layers)]
        v = [torch.zeros_like(layer) for layer in k]
        idx = [torch.zeros_like(layer) for layer in k]
        loc = [*range(128,256),512]
        pool = NS(_enable_hisparse=False,index_k_layer_id_mapping=dict(enumerate(range(layers))),
                  index_kv_layer_id_mapping={},main_pool=NS(head_num=1),page_size=128,
                  get_key_buffer=k.__getitem__, get_value_buffer=v.__getitem__,get_index_k_buffer=idx.__getitem__)
        scheduler = NS(enable_hisparse=False,hisparse_coordinator=None,
                       token_to_kv_pool_allocator=NS(get_kvcache=lambda:pool),
                       req_to_token_pool=NS(req_to_token=torch.tensor([loc])))
        ids = list(range(n))
        req = NS(origin_input_ids=ids,kv=NS(req_pool_idx=0))
        main, ipool, locations = destination(scheduler, req)
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            files={}
            def save(rel,data):
                path=root/rel
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(data))
                return hashlib.sha256(path.read_bytes()).hexdigest()
            files["rank-1/mapping.json"]=save("rank-1/mapping.json",dict(worker_rank=1,layers_checked=list(range(layers))))
            for start,count in ((0,128),(128,1)):
                rel=f"rank-1/chunk-{start:08d}"
                (root/rel).mkdir()
                pieces,checks={},[]
                for layer in range(layers):
                    t=torch.arange(start,start+count).view(-1,1,1).expand(-1,1,128).to(torch.bfloat16)
                    tensors=dict(main_k=t+layer,main_v=t+layer+1,index_k=t+layer+2)
                    name=f"layer-{layer:02d}.pt"
                    torch.save(tensors,root/rel/name)
                    pieces[name]=hashlib.sha256((root/rel/name).read_bytes()).hexdigest()
                    checks.append(hashlib.sha256(tensors["index_k"].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                key=rel+"/receipt.json"
                files[key]=save(key,dict(prefix=start,count=count,input_chunk_sha256=handoff.ids_hash(ids[start:start+count]),files=pieces,index_sha256=checks))
            response=save("response-private.json",dict(meta_info=dict(output_token_logprobs=[[-0.3,17]])))
            manifest=dict(first_token_id=17,schema="minimax-tp4-prefill-v1",index_replicas_equal=True,files=files,
                          main_source_rank_for_tp8=[i//2 for i in range(8)],prompt_tokens=n,input_sha256=handoff.ids_hash(ids),response_sha256=response)
            self.assertEqual(handoff.restore(root,manifest,3,ids,main,ipool,locations,locations),(17,-0.3))
            for layer,buffers in enumerate(zip(k,v,idx)):
                for offset,buf in enumerate(buffers):
                    self.assertEqual(buf[512,0,0].item(),128+layer+offset)
                    self.assertEqual(buf[256,0,0].item(),0)
        scheduler.enable_hisparse=True
        with self.assertRaises(ValueError):
            destination(scheduler,req)

    def test_real_overlay_and_argv(self):
        release=Path(os.environ["MINIMAX_RELEASE_INSPECTION"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=root/"sglang/srt/disaggregation"
            shutil.copytree(release/"tp8_file_consumer_v1/overlay",d)
            runner_dir=root/"bundle"
            shutil.copytree(release/"tp8_import_graph_b8_v1",runner_dir)
            repair_wave(runner_dir/"import_wave.py")
            import sys
            from unittest.mock import patch
            with patch.object(sys,"path",[str(runner_dir),*sys.path]):
                spec=importlib.util.spec_from_file_location("pinned_b8",runner_dir/"run.py")
                runner=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(runner)
                enable_overlap(runner)
                enable_resident(runner)
                runner.patch_overlay(root)
                cmd=runner.base.command(NS(model=root,port=10,context=40000,mem_fraction=.94),"import")
                self.assertIn("benchmarks.minimax_resident",cmd)
                for bad in ("--enable-hisparse","--hisparse-config","--disable-overlap-schedule"):
                    self.assertNotIn(bad,cmd)
                self.assertIn("--cuda-graph-config",cmd)
                self.assertIn("from benchmarks.minimax_resident import commit",(d/"file_handoff.py").read_text())
                self.assertIn("resident=True",(d/"import_wave.py").read_text())
