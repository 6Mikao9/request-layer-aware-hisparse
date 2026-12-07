import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock,patch

import numpy as np
from benchmarks.vllm_test_geometry_fixtures import minimax_config

from benchmarks.vllm_hma_batch_producer import prepare
from benchmarks import vllm_hma_producer as producer


class BatchProducer(unittest.TestCase):
    def test_two_prompts_share_model_and_capture_once(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            model=root/"model";model.mkdir()
            (model/"config.json").write_text(json.dumps(minimax_config()))
            (model/"tokenizer.json").write_bytes(b"{}")
            manifest=root/"manifest";manifest.write_bytes(b"weights")
            workload=root/"workload"
            workload.write_text('{"input_ids":[4,8]}\n{"input_ids":[4,9]}\n')
            target=root/"capture";target.mkdir()
            entries=prepare(target,workload,model,manifest)
            dist=Mock()
            dist.get_world_size.return_value=8
            dist.get_rank.return_value=0
            dist.all_gather_object.side_effect=lambda dest,v: dest.__setitem__(slice(None),[v]*8)
            import types
            torch=types.ModuleType("torch");torch.distributed=dist;torch.cuda=Mock()
            class Runner:
                def execute_model(self,out): return out
            native_init=Mock(return_value={})
            module=N(init_kv_cache=native_init,GPUModelRunner=Runner)
            with patch.dict(os.environ,VLLM_HMA_SSD_CAPTURE=str(target)),patch.dict(
                "sys.modules",{"torch":torch,"torch.distributed":dist}),patch.object(producer,"pin_live_engine"),patch.object(
                producer,"registered_rows",return_value=({},"a"*64)),patch.object(producer,"capture") as save:
                producer.install(module)
                module.init_kv_cache()
                worker=Runner()
                worker.vllm_config=N(model_config=N(model=str(model),hf_text_config=minimax_config()["text_config"]))
                for i in (0,0,1):
                    rid=f"r{i}"
                    ids=[4,8+i]
                    token=77+i
                    worker.req_states=N(req_id_to_index={rid:0},prompt_len=N(np=[2]),prefill_len=N(np=[2]),
                        all_token_ids=N(gpu=np.array([ids+[token]])),last_sampled_tokens=np.array([[token]]))
                    out=N(scheduled_cached_reqs=N(req_ids=[rid],num_computed_tokens=[2],resumed_req_ids=[]),
                          num_scheduled_tokens={rid:1})
                    self.assertIs(worker.execute_model(out),out)
                self.assertEqual(save.call_count,2)
                native_init.assert_called_once()
                self.assertEqual([str(call.args[0]) for call in save.call_args_list],[e["capture"] for e in entries])
                self.assertEqual([call.args[1].first_token for call in save.call_args_list],[77,78])

    def test_duplicate_input_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"tokenizer.json").write_bytes(b"x")
            src=root/"data";src.write_text('{"input_ids":[4]}\n'*2)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                prepare(root,src,root,src)

    def test_natural_first_token_eos_keeps_denominator_without_a_fake_ssd_file(self):
        from benchmarks.vllm_hma_batch_producer import drive
        with TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/"model";model.mkdir()
            (model/"config.json").write_text(json.dumps(minimax_config()))
            (model/"tokenizer.json").write_text("{}")
            inputs=root/"inputs";inputs.write_text('{"input_ids":[4]}\n{"input_ids":[5]}\n')
            entries=prepare(root,inputs,model,inputs)
            (root/"launch.json").write_text(json.dumps(dict(reference_budget=8,output_policy="natural")))
            with patch("benchmarks.vllm_hma_batch_producer.complete",return_value=([42],"stop")):
                drive(root,"http://local","model",8,"natural")
            self.assertEqual(len(json.loads((root/"cohort.json").read_bytes())),2)
            for e in entries:
                ref=json.loads(Path(e["reference"]).read_bytes())
                self.assertTrue(ref["terminal_at_boundary"])
                self.assertEqual((ref["finish_reason"],ref["decode_tokens"]),("stop",[]))

    def test_fixed_policy_enforces_native_request_and_finish(self):
        from io import BytesIO
        from benchmarks.vllm_hma_batch_producer import complete,budget_for
        self.assertEqual(budget_for("fixed-512",None),512)
        with self.assertRaises(ValueError): budget_for("fixed-512",511)
        for reason,n in [("length",512),("stop",512),("length",511)]:
            body={"choices":[{"token_ids":[9]*n,"finish_reason":reason}]}
            with patch("benchmarks.vllm_hma_batch_producer.urlopen",
                        return_value=BytesIO(json.dumps(body).encode())) as req:
                if n==512 and reason=="length":
                    ids,_=complete("http://local","m",[1,2],512,"fixed-512")
                    self.assertEqual(len(ids),512)
                else:
                    with self.assertRaises(ValueError): complete("http://local","m",[1,2],512,"fixed-512")
                payload=json.loads(req.call_args.args[0].data)
                self.assertEqual((payload["ignore_eos"],payload["max_tokens"]),(True,512))
