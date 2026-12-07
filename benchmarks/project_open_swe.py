"""Select frozen 96–128 Ki Open-SWE examples and genuine earlier 48–64 Ki assistant boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


SOURCE = "nvidia/Open-SWE-Traces"
REV = "768a29de1f38aa1444b3f27ffab295fe8fc8bbf8"
WORKLOAD = "cb21de4c814388cead165918cb40b65aa766f0a86edcca1ce9b95a8680fa4065"
AUDIT = "07cff8fbba94ed7d29484023bbf5077760311aa16df28cacb4e081808e7af980"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def token_hash(ids):
    return hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def earlier(row, tok):
    messages = row["messages"]
    # Use the signed full-prompt length only to order candidate boundaries.
    # Membership is always decided by actual tokenizer output.
    sizes=[len(json.dumps(m,ensure_ascii=False)) for m in messages]
    chars=sum(sizes)
    target=chars * 57344 / row["input_tokens"]
    candidates=[]
    position=0
    for i, size in enumerate(sizes):
        if i:
            candidates.append((abs(position-target),i))
        position+=size
    for _,i in sorted(candidates):
        msg = messages[i]
        if (msg["role"] != "assistant" or messages[i-1]["role"] not in ("user","tool")
                or not any(msg.get(k) for k in ("content","tool_calls","reasoning_content"))):
            continue
        ids = tok.apply_chat_template(messages[:i],tools=row["tools"],tokenize=True,
                                      add_generation_prompt=True,truncation=False)
        if hasattr(ids,"keys"):
            ids = ids["input_ids"]
        if 49152 <= len(ids) < 65536:
            return i, ids
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("scan","sealed","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--per-bucket",type=int,default=48)
    p.add_argument("--exclude",type=Path,action="append",default=[],help="previous sealed requests.jsonl")
    a=p.parse_args()
    if a.out.exists() or a.per_bucket<1 or a.out.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("choose a fresh private output and positive target")
    os.umask(0o077)
    audit_path=a.scan/"audit.json"
    raw=a.scan/"selected.private.jsonl"
    body=a.sealed/"requests.jsonl"
    mf=json.loads((a.sealed/"manifest.json").read_bytes())
    audit=json.loads(audit_path.read_bytes())
    if not (sha(audit_path)==AUDIT==mf["scan_audit_sha256"] and sha(body)==WORKLOAD==mf["workload_sha256"]
            and sha(raw)==audit["selected_sha256"]==mf["input_sha256"]
            and (mf["source"],mf["revision"],mf["count"])==(SOURCE,REV,519)):
        raise ValueError("requires complete pinned Open-SWE 519 scan and seal")
    pins=mf["tokenizer_files"]
    if not {"config.json","tokenizer.json"} <= pins.keys() or any(
            Path(k).name!=k or sha(a.checkpoint/k)!=v for k,v in pins.items()):
        raise ValueError("checkpoint tokenizer differs from source seal")
    used,hashes=set(),set()
    for path in a.exclude:
        with path.open("rb") as stream:
            for line in stream:
                r=json.loads(line)
                used.add(r["source_tag"])
                hashes.add(token_hash(r["input_ids"]))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.checkpoint,trust_remote_code=True,local_files_only=True)
    lengths=[]
    counts={}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage=Path(tmp,"pack")
        scan,seal=stage/"scan",stage/"sealed"
        scan.mkdir(parents=True)
        seal.mkdir()
        with (scan/"selected.private.jsonl").open("w",encoding="utf-8") as selected, (seal/"requests.jsonl").open("w",encoding="utf-8") as requests:
            for lower,upper in ((98304,131072),(49152,65536)):
                count=0
                with raw.open("rb") as left,body.open("rb") as right:
                    for line,original in zip(left,right,strict=True):
                        row=json.loads(line)
                        tag=row["source_tag"]
                        if tag in used:
                            continue
                        if lower==98304 and not lower<=row["input_tokens"]<upper:
                            continue
                        r=json.loads(original)
                        if (tag!=r["source_tag"] or (row["source"]["repo"],row["source"]["revision"])!=(SOURCE,REV)
                                or row["split"]!=r["split"] or r["split"]!="validation"
                                or token_hash(r["input_ids"])!=row["input_sha256"]):
                            raise ValueError("scan/seal mismatch")
                        if lower==49152:
                            result=earlier(row,tok)
                            if result is None:
                                continue
                            end,ids=result
                            row.update(messages=row["messages"][:end],checkpoint=end,input_tokens=len(ids),input_sha256=token_hash(ids))
                            r.update(input_ids=ids,request_alias="open48-"+row["input_sha256"][:20])
                        if row["input_sha256"] in hashes:
                            continue
                        used.add(tag)
                        hashes.add(row["input_sha256"])
                        selected.write(json.dumps(row,ensure_ascii=False)+"\n")
                        requests.write(json.dumps(r,separators=(",",":"))+"\n")
                        lengths.append(len(r["input_ids"]))
                        count+=1
                        if count==a.per_bucket:
                            break
                counts[f"{lower}-{upper}"]=count
        source_hash=sha(scan/"selected.private.jsonl")
        summary=dict(source=SOURCE,revision=REV,source_scan_sha256=AUDIT,source_workload_sha256=WORKLOAD,
                     selected_sha256=source_hash,counts=counts,budget=64,shards=audit["shards"],split="validation")
        (scan/"audit.json").write_text(json.dumps(summary))
        result=dict(mf,count=len(lengths),input_sha256=source_hash,workload_sha256=sha(seal/"requests.jsonl"),
                    prompt_lengths=lengths,budgets=[64]*len(lengths),scan_audit_sha256=sha(scan/"audit.json"))
        (seal/"manifest.json").write_text(json.dumps(result))
        os.rename(stage,a.out)
        print(json.dumps(dict(counts=counts,workload_sha256=result["workload_sha256"])))


if __name__=="__main__":
    main()
