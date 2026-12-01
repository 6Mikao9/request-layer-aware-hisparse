"""Re-tokenize private, sealed Open-SWE assistant boundaries using target-native rendering."""
import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import tempfile

from benchmarks.project_open_swe import SOURCE,REV,AUDIT,WORKLOAD,sha,token_hash


def obj_hash(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def sources(scan,sealed,selection,unmatched=None):
    raw=scan/"selected.private.jsonl"
    body=sealed/"requests.jsonl"
    audit=json.loads((scan/"audit.json").read_bytes())
    mf=json.loads((sealed/"manifest.json").read_bytes())
    if ((mf["source"],mf["revision"])!=(SOURCE,REV) or sha(raw)!=audit["selected_sha256"]
            or sha(raw)!=mf["input_sha256"] or sha(body)!=mf["workload_sha256"]
            or sha(scan/"audit.json")!=mf["scan_audit_sha256"]):
        raise ValueError("scan and sealed token data do not match their provenance")
    if mf["scan_audit_sha256"]==AUDIT and mf["workload_sha256"]!=WORKLOAD:
        raise ValueError("original 519 workload digest differs")
    if mf["scan_audit_sha256"]!=AUDIT and (audit.get("source_scan_sha256"),audit.get("source_workload_sha256"))!=(AUDIT,WORKLOAD):
        raise ValueError("input does not trace to the frozen Open-SWE scan")
    wanted=None
    if selection:
        wanted={}
        with selection.open("rb") as stream:
            for line in stream:
                r=json.loads(line)
                if r.get("split")!="validation":
                    if unmatched is not None:
                        unmatched.append(dict(source_tag=r["source_tag"],split=r.get("split"),
                                              status="selection_not_validation"))
                    continue
                if r["source_tag"] in wanted:
                    raise ValueError("short selection contains duplicate heldout source tags")
                wanted[r["source_tag"]]=token_hash(r["input_ids"])
    matched=set()
    with raw.open("rb") as left,body.open("rb") as right:
        for line,original in zip(left,right,strict=True):
            row,r=json.loads(line),json.loads(original)
            tag=row["source_tag"]
            if tag!=r["source_tag"] or (row["source"]["repo"],row["source"]["revision"])!=(SOURCE,REV):
                raise ValueError("source identity mismatch")
            if wanted is not None and tag not in wanted:
                continue
            old=token_hash(r["input_ids"])
            if (row["split"]!=r["split"] or r["split"]!="validation" or old!=row["input_sha256"]
                    or (wanted is not None and wanted[tag]!=old)):
                raise ValueError("selected boundary or original token digest differs")
            matched.add(tag)
            yield row
    if wanted is not None:
        for tag in wanted.keys()-matched:
            record=dict(source_tag=tag,source_input_sha256=wanted[tag],status="no_matching_open_swe_boundary")
            if unmatched is not None: unmatched.append(record)


def native_tokenizer(checkpoint,family):
    from transformers import AutoTokenizer
    if family=="glm51":
        tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=True)
        template=tok.get_chat_template(tools=[{"type":"function","function":{"name":"example"}}])
        renderer=dict(kind="checkpoint_jinja",template_sha256=hashlib.sha256(template.encode()).hexdigest())
    else:
        from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer
        from vllm.tokenizers import deepseek_v4,deepseek_v4_encoding
        tok=DeepseekV4Tokenizer.from_pretrained(checkpoint,local_files_only=True)
        renderer=dict(kind="vllm_native_deepseek_v4",sources={
            mod.__name__:sha(Path(inspect.getfile(mod))) for mod in (deepseek_v4,deepseek_v4_encoding)})
        renderer["template_sha256"]=obj_hash(renderer["sources"])
    return tok,renderer


def recode(rows,tok,out,bins,limit,reserve,*,family,renderer):
    seen,tokens_seen=set(),set()
    counts=Counter()
    accepted=0
    with (out/"requests.jsonl").open("x",encoding="utf8") as requests, (out/"boundaries.jsonl").open("x",encoding="utf8") as audit:
        for row in rows:
            msgs,tools=row["messages"],row["tools"]
            tag=row["source_tag"]
            rec=dict(source_tag=tag,split=row["split"],checkpoint=row["checkpoint"],source=row["source"],
                     source_input_sha256=row["input_sha256"],source_tokens=row["input_tokens"],
                     messages_sha256=obj_hash(msgs),tools_sha256=obj_hash(tools))
            if not msgs or msgs[-1].get("role") not in ("user","tool") or not isinstance(tools,list):
                raise ValueError("expected original user/tool to assistant boundary with structured tools")
            reason=None
            if tag in seen:
                reason="duplicate_source_tag"
            else:
                seen.add(tag)
                try:
                    opts=dict(tools=tools,add_generation_prompt=True,truncation=False)
                    prompt=tok.apply_chat_template(msgs,tokenize=False,**opts)
                    ids=tok.apply_chat_template(msgs,tokenize=True,**opts)
                    if hasattr(ids,"keys"):
                        ids=ids["input_ids"]
                    if not isinstance(prompt,str) or not ids or any(type(i)!=int or i<0 for i in ids):
                        raise ValueError("invalid native rendering")
                    template_hash=renderer["template_sha256"]
                    if family=="glm51":
                        template_hash=hashlib.sha256(tok.get_chat_template(tools=tools).encode()).hexdigest()
                except Exception as exc:
                    reason="renderer_error"
                    rec["error_type"]=type(exc).__name__
                if reason is None:
                    h=token_hash(ids)
                    bucket=next((f"{lo}-{hi}" for lo,hi in bins if lo<=len(ids)<hi),None)
                    rec.update(target_tokens=len(ids),input_sha256=h,bucket=bucket,
                               rendered_sha256=hashlib.sha256(prompt.encode()).hexdigest(),template_sha256=template_hash)
                    if len(ids)+reserve>limit: reason="context_overflow"
                    elif not bucket: reason="outside_target_buckets"
                    elif h in tokens_seen: reason="duplicate_target_tokens"
                    else:
                        tokens_seen.add(h)
                        r=dict(source_tag=tag,source=row["source"],split="validation",checkpoint=row["checkpoint"],
                               request_alias=family+"-"+h[:24],workload="open-swe-"+bucket,
                               input_tokens=len(ids),input_ids=ids,max_new_tokens=reserve-1,
                               input_sha256=h,bucket=bucket,tools_sha256=rec["tools_sha256"])
                        requests.write(json.dumps(r,separators=(",",":"))+"\n")
                        accepted+=1
                        counts["bucket_"+bucket]+=1
            rec["status"]=reason or "accepted"
            counts[rec["status"]]+=1
            audit.write(json.dumps(rec,ensure_ascii=False)+"\n")
    return accepted,dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",action="append",required=True,nargs=3,metavar=("SCAN_DIR","SEALED_DIR","SELECTION_OR_DASH"))
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--model-revision",required=True)
    p.add_argument("--family",choices=("glm51","dsv4"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--bucket",action="append",help="inclusive:exclusive target tokens, repeatable")
    p.add_argument("--context-limit",type=int)
    p.add_argument("--decode-tokens",type=int,default=512)
    a=p.parse_args()
    os.umask(0o077)
    root=Path(__file__).resolve().parents[1]
    if a.out.exists() or any(Path(s).resolve().is_relative_to(root) for group in a.source for s in group if s!="-") or a.out.resolve().is_relative_to(root):
        p.error("use private input paths and a fresh private output outside the checkout")
    if not re.fullmatch("[a-fA-F0-9]{40}|[a-fA-F0-9]{64}",a.model_revision):
        p.error("provide the immutable target model revision")
    bins=sorted(tuple(map(int,s.split(":"))) for s in (a.bucket or ["8192:12288","24576:32768","49152:65536","98304:131072"]))
    if any(len(b)!=2 or not 0<=b[0]<b[1] for b in bins) or any(x[1]>y[0] for x,y in zip(bins,bins[1:])):
        p.error("target buckets must be positive nonoverlapping intervals")
    model=a.checkpoint.resolve(strict=True)
    cfg=json.loads((model/"config.json").read_bytes())
    arch="GlmMoeDsaForCausalLM" if a.family=="glm51" else "DeepseekV4ForCausalLM"
    if arch not in cfg.get("architectures",[]):p.error("wrong model family for checkpoint")
    limit=a.context_limit or cfg["max_position_embeddings"]
    if not 0<a.decode_tokens<limit<=cfg["max_position_embeddings"]:p.error("invalid context/output budget")
    tok,renderer=native_tokenizer(model,a.family)
    pins={str(path.relative_to(model)):sha(path) for pattern in ("config.json","tokenizer*","special_tokens_map.json",
        "added_tokens.json","*.jinja","chat_templates/*.jinja","*.model","merges.txt","vocab.json","*.py")
        for path in model.glob(pattern) if path.is_file()}
    sources_used=[]
    unmatched=[]
    def batch():
        for sc,se,sel in a.source:
            scan,sealed=Path(sc),Path(se)
            selected=None if sel=="-" else Path(sel)
            sources_used.append(dict(scan_audit_sha256=sha(scan/"audit.json"),seal_manifest_sha256=sha(sealed/"manifest.json"),
                                     selection_sha256=sha(selected) if selected else None))
            yield from sources(scan,sealed,selected,unmatched)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as temp:
        stage=Path(temp)/"sealed";stage.mkdir(mode=0o700)
        n,counts=recode(batch(),tok,stage,bins,limit,a.decode_tokens+1,family=a.family,renderer=renderer)
        if unmatched:
            with (stage/"boundaries.jsonl").open("a",encoding="utf8") as stream:
                for record in unmatched: stream.write(json.dumps(record)+"\n")
            counts.update(Counter(record["status"] for record in unmatched))
        import transformers
        mf=dict(source=SOURCE,revision=REV,family=a.family,model_revision=a.model_revision,
                tokenizer_class=type(tok).__name__,tokenizer_files=pins,tokenizer_sha256=obj_hash(pins),
                transformers_version=transformers.__version__,renderer=renderer,source_packs=sources_used,
                generation_prompt=True,truncation=False,context_limit=limit,reserve_output_tokens=a.decode_tokens+1,
                target_buckets=bins,count=n,counts=counts,workload_sha256=sha(stage/"requests.jsonl"),
                boundaries_sha256=sha(stage/"boundaries.jsonl"))
        (stage/"manifest.json").write_text(json.dumps(mf,indent=2),encoding="utf8")
        os.rename(stage,a.out)
    print(json.dumps(dict(count=n,counts=counts,workload_sha256=mf["workload_sha256"])))
    if not n: raise SystemExit(2)


if __name__=="__main__": main()
