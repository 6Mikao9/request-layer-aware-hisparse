"""Uninstrumented open-loop /v1/completions replay. Run from the repository root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen

from benchmarks.compare_runs import quantile


def send(url, model, row, budget, origin, timeout):
    uid, due, ids = row
    now = lambda: time.perf_counter() - origin
    record = dict(id=uid, due_s=due, dispatch_s=now(), input_tokens=len(ids), finish="failed",
                  tokens=0, ttft_s=None, tpot_s=None)
    body = dict(model=model, prompt=ids, max_tokens=budget, temperature=0, stream=True,
                stream_options={"include_usage": True}, n=1)
    first = reason = tokens = None
    try:
        req = Request(url.rstrip("/")+"/v1/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "X-Request-Id": uid})
        with urlopen(req, timeout=timeout) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if event.get("usage"):
                    tokens = event["usage"]["completion_tokens"]
                for choice in event.get("choices", []):
                    if choice.get("text") and first is None:
                        first = now()
                    reason = choice.get("finish_reason") or reason
        if reason not in ("stop", "length") or type(tokens) is not int or not 0 <= tokens <= budget:
            raise ValueError("missing finish or invalid server token count")
        completed = now()
        record.update(finish=reason, tokens=tokens, first_visible_s=first, completed_s=completed, ttft_s=None if first is None else first-due,
                      tpot_s=None if tokens < 2 or first is None else (completed-first)/(tokens-1))
    except Exception as exc:
        record["error_type"] = type(exc).__name__
    return dict(record, end_s=now())


def summarize(rows, ttft, tpot):
    duration = max(r["end_s"] for r in rows)
    ok = [r for r in rows if r["finish"] in ("stop","length")]
    good = [r for r in ok if r["finish"] == "stop" and r["ttft_s"] is not None and r["ttft_s"] <= ttft
            and r["tpot_s"] is not None and r["tpot_s"] <= tpot]
    stats = {}
    for key in ("ttft_s","tpot_s"):
        vals = sorted(r[key] for r in ok if r[key] is not None)
        stats[key] = dict(n=len(vals), **{f"p{q}":quantile(vals,q/100) if vals else None for q in (50,95,99)})
    return dict(offered=len(rows), finish_counts={v:sum(r["finish"]==v for r in rows)
                for v in ("stop","length","failed")}, duration_s=duration,
                tokens_per_s=sum(r["tokens"] for r in ok)/duration,
                natural_stop_goodput_req_s=len(good)/duration, compliant=len(good), latency=stats)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    cmp=sub.add_parser("compare")
    cmp.add_argument("runs",type=Path,nargs=2)
    run=sub.add_parser("run")
    for name in ("workload","launch","out"):
        run.add_argument("--"+name,type=Path,required=True)
    for name in ("url","model","gpu-budget","host-budget"):
        run.add_argument("--"+name,required=True)
    for name,typ in (("rate",float),("workers",int),("warmup",int),("max-tokens",int),
                     ("ttft-slo",float),("tpot-slo",float)):
        run.add_argument("--"+name,type=typ,required=True)
    run.add_argument("--timeout",type=float,default=3600)
    a=p.parse_args()
    if a.action=="compare":
        reports=[json.loads(path.read_bytes()) for path in a.runs]
        if reports[0]["plan"]!=reports[1]["plan"]:
            p.error("paired schedules, sampling, SLOs, workers or declared budgets differ")
        print(json.dumps([r["summary"] for r in reports],indent=2))
        return
    launch=json.loads(a.launch.read_bytes())
    if launch["diagnostic"] or list(a.launch.parent.glob("rank-*.jsonl")):
        p.error("clean launch required")
    if any(not math.isfinite(x) or x<=0 for x in (a.rate,a.workers,a.max_tokens,a.ttft_slo,a.tpot_slo,a.timeout,a.warmup)):
        p.error("positive workload, timing and warmup parameters required")
    raw=a.workload.read_bytes()
    if launch["workload_sha256"] != hashlib.sha256(raw).hexdigest():
        p.error("launch workload differs from replay workload")
    inputs=[json.loads(line)["input_ids"] for line in raw.splitlines() if line.strip()]
    if a.warmup>=len(inputs) or any(not isinstance(ids,list) or not ids or any(type(t)!=int or t<0 for t in ids) for ids in inputs):
        p.error("expected disjoint warmup and measured tokenized rows")
    plan={k:getattr(a,k) for k in ("model","gpu_budget","host_budget","rate","workers","warmup","max_tokens","ttft_slo","tpot_slo","timeout")}
    plan["workload_sha256"]=hashlib.sha256(raw).hexdigest()
    with a.out.open("x",encoding="utf8") as out, ThreadPoolExecutor(a.workers) as pool:
        for i,ids in enumerate(inputs[:a.warmup]):
            if send(a.url,a.model,(f"warm-{i}",0,ids),a.max_tokens,time.perf_counter(),a.timeout)["finish"]=="failed":
                raise RuntimeError("warmup failed")
        origin=time.perf_counter()
        futures=[]
        for i,ids in enumerate(inputs[a.warmup:]):
            due=i/a.rate
            time.sleep(max(0,origin+due-time.perf_counter()))
            futures.append(pool.submit(send,a.url,a.model,(f"req-{i}",due,ids),a.max_tokens,origin,a.timeout))
        rows=[f.result() for f in futures]
        json.dump(dict(plan=plan,launch=launch,records=rows,summary=summarize(rows,a.ttft_slo,a.tpot_slo)),out,indent=2)


if __name__=="__main__":
    main()
