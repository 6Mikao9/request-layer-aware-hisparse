import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from benchmarks.prepare_swe_dsa import build, prefixes


class TraceTests(unittest.TestCase):
    def test_prefix_preserves_turns_and_history_excludes_entire_instance(self):
        turns = [dict(role=r,text=t) for r,t in (("system","system"),("user","issue"),("ai","first"),
                                                  ("user","tool output"),("ai","second"))]
        self.assertEqual([i for i,_ in prefixes(turns,5)],[2,4])
        self.assertEqual([m["role"] for m in list(prefixes(turns,1))[0][1]],["system","user","assistant","user"])
        names=["history","history","fresh","fresh"]
        arrow=NS(read=lambda **kw: NS(column=lambda i:NS(to_pylist=lambda:names)),
                 iter_batches=lambda **kw:[NS(to_pylist=lambda:[dict(instance_id=n,trajectory=turns[:3] if i==2 else turns) for i,n in enumerate(names)])])
        tokenizer=NS(apply_chat_template=lambda msgs,**kw:[len(msgs)]*(32769 if len(msgs)==4 else 8))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            history=root/"history"
            history.write_text('{"origin_row":1}')
            args=NS(out=root/"pack", checkpoint=root,model_revision="r",parquet=root/"s.parquet",
                    history=history,history_row_key="origin_row",batch_size=1,max_chars=1000,per_bucket=48,
                    max_prefixes=5,max_new_tokens=4)
            build(args,tokenizer,arrow)
            manifest=json.loads((args.out/"manifest.json").read_text())
            self.assertEqual(manifest["excluded_instances"],1)
            self.assertEqual(len(manifest["requests"]),1)
            row=manifest["requests"][0]
            self.assertEqual((row["source_id"], row["origin_row"],row["before_ai_turn"]),("fresh",3,4))
            self.assertEqual((row["tokens"], row["bucket_upper"]), (32769, 65536))
            self.assertEqual(json.loads((args.out/row["file"]).read_text())["input_ids"],
                             json.loads((args.out/"workloads.jsonl").read_text())["input_ids"])
