import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from benchmarks.recode_open_swe import recode,obj_hash,sources
from benchmarks.project_open_swe import REV,SOURCE,AUDIT,WORKLOAD,sha,token_hash


class RecodeTests(unittest.TestCase):
    def test_target_native_tools_boundaries_buckets_and_discards(self):
        class Native:
            def get_chat_template(self,tools): return "native"
            def apply_chat_template(self,msgs,*,tokenize,tools,add_generation_prompt,truncation):
                assert tools==[{"name":"real"}] and add_generation_prompt and not truncation
                n=int(msgs[-1]["content"])
                return list(range(n)) if tokenize else f"real:{n}"
        def row(tag,n):
            return dict(messages=[dict(role="tool",content=str(n))],tools=[dict(name="real")],
                        source_tag=tag,split="validation",checkpoint=1,input_sha256="old",input_tokens=100,
                        source=dict(repo=SOURCE,revision=REV))
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            accepted,status=recode([row("a",5),row("b",6),row("c",17),row("d",9),row("z",5),row("a",5)],
                Native(),d,[(4,7)],20,5,family="glm51",renderer={"template_sha256":"abc"})
            self.assertEqual(accepted,2)
            self.assertEqual([status[k] for k in ("duplicate_source_tag","duplicate_target_tokens","context_overflow","outside_target_buckets")],[1]*4)
            out=[json.loads(l) for l in (d/"requests.jsonl").read_text().splitlines()]
            self.assertEqual([(r["source_tag"],len(r["input_ids"])) for r in out],[("a",5),("b",6)])
            self.assertEqual(out[0]["tools_sha256"],obj_hash([{"name":"real"}]))

    def test_unmatched_short_tag_is_reported_without_synthesizing_text(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            original=dict(input_ids=[1],split="validation",source_tag="a")
            row=dict(source_tag="a",source=dict(repo=SOURCE,revision=REV),split="validation",input_sha256=token_hash([1]))
            (d/"selected.private.jsonl").write_text(json.dumps(row))
            (d/"requests.jsonl").write_text(json.dumps(original))
            h=sha(d/"selected.private.jsonl")
            (d/"audit.json").write_text(json.dumps(dict(source_scan_sha256=AUDIT,source_workload_sha256=WORKLOAD,selected_sha256=h)))
            (d/"manifest.json").write_text(json.dumps(dict(source=SOURCE,revision=REV,input_sha256=h,workload_sha256=sha(d/"requests.jsonl"),scan_audit_sha256=sha(d/"audit.json"))))
            (d/"short").write_text(json.dumps(dict(original,source_tag="different")))
            missing=[]
            self.assertEqual(list(sources(d,d,d/"short",missing)),[])
            self.assertEqual(missing[0]["source_tag"],"different")
