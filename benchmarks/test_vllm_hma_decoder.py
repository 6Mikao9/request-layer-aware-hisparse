import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.vllm_hma_decoder import main
from benchmarks.vllm_hma_preflight import boundary_case
from benchmarks.vllm_hma_producer import ids_hash


class Receiver(unittest.TestCase):
    def test_exact_and_partial_page_scheduler_boundaries(self):
        for n in (127,128,129,201):
            self.assertEqual(boundary_case(n),n)
            with self.assertRaisesRegex(ValueError,"recompute"):
                boundary_case(n,scheduled=2)

    def test_native_request_binds_boundary_and_suffix(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            ids=[11,12,13]
            (root/"ids").write_text(json.dumps(ids))
            (root/"job.json").write_text(json.dumps(dict(input_ids_sha256=ids_hash(ids),prompt_tokens=3)))
            (root/"complete.json").write_text(json.dumps(dict(first_token=101)))
            (root/"ref").write_text(json.dumps(dict(tokens=[101,102,103],input_ids_sha256=ids_hash(ids),budget=8)))
            for r in range(8):
                (root/f"loaded-rank-{r}.json").write_text(json.dumps(dict(loaded_prompt_tokens=3,scheduled_tokens=1,
                    first_token=101,resident_and_index_regions=120)))
            argv=["x","decode-request","--capture",str(root),"--input-ids",str(root/"ids"),
                  "--reference",str(root/"ref"),"--tokens","8","--model","minimax","--url","http://127.0.0.1:8000",
                  "--out",str(root/"out")]
            def completion(req,timeout):
                body=json.loads(req.data)
                self.assertEqual(body["prompt"],[11,12,13,101])
                self.assertEqual(body["max_tokens"],7)
                return io.BytesIO(b'{"choices":[{"token_ids":[102,103]}]}')
            with patch.object(sys,"argv",argv),patch("benchmarks.vllm_hma_decoder.urlopen",completion):
                main()
            self.assertEqual(json.loads((root/"out").read_text())["tokens"],[102,103])

class NativeWave(unittest.TestCase):
    def test_multi_request_completely_host_history_and_partial_tail(self):
        from benchmarks.vllm_hma_wave_plan import Destination,plan_wave
        a=Destination("a",257,65,0,(3,),(6,7,8),((0,0,13),(0,0,14)))
        b=Destination("b",256,66,1,(4,),(9,10),((0,15),(0,16)))
        plans=plan_wave([a,b],128,4)
        self.assertEqual([p["rows"] for p in plans["a"]],[128,128,1])
        self.assertEqual(plans["b"][-1]["resident_blocks"],(15,16))
        from dataclasses import replace
        for invalid in (replace(b,host_blocks=(3,)),replace(b,resident_pages=((0,0),(0,16)))):
            with self.assertRaises(ValueError):
                plan_wave([a,invalid],128,4)
