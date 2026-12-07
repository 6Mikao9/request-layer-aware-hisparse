"""Token-ID stream cadence for a sealed, fresh native file-P/D wave."""
import json
from benchmarks.pd_client_cadence import summarize
from time import perf_counter_ns
from urllib.request import Request,urlopen


def compare_outputs(outputs, refs):
    checks = []
    for index, (observed, ref) in enumerate(zip(outputs, refs)):
        expected = ref[1:]
        first = next((i for i, (a, b) in enumerate(zip(expected, observed), 1) if a != b),
                     min(len(expected), len(observed)) + 1 if len(expected) != len(observed) else None)
        checks.append(dict(index=index, expected_tokens=len(expected), observed_tokens=len(observed),
                           exact_match=first is None, first_differing_ordinal=first))
    return checks


def output_summary(checks):
    differences = [row for row in checks if not row["exact_match"]]
    return dict(exact_match=not differences, divergent_requests=len(differences),
                first_differing_ordinal=min((row["first_differing_ordinal"] for row in differences), default=None),
                per_request=checks)


def stream_wave(url,body,refs,warm,steps,*,allow_output_differences=False,
                save_outputs=None,open_request=urlopen,clock=perf_counter_ns):
    if warm<1 or steps<1 or any(len(ref)-1<warm+steps for ref in refs):
        raise ValueError("each P reference needs a suffix covering the measured warmup+steps window")
    payload=dict(body,stream=True)
    req=Request(url.rstrip("/")+"/v1/completions",json.dumps(payload).encode(),{"Content-Type":"application/json"})
    rows=[dict(tokens=[],arrivals_ns=[],finish=None) for _ in refs]
    events={i:[] for i in range(len(rows))}
    origin=clock()
    done=False
    with open_request(req,timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data=line[5:].strip()
            if data==b"[DONE]":
                done=True
                break
            now=clock()-origin
            event=json.loads(data)
            if "error" in event:
                raise ValueError("native stream error")
            for choice in event["choices"]:
                i=choice["index"]
                if type(i) is not int or not 0<=i<len(rows):
                    raise ValueError("foreign stream index")
                row=rows[i]
                ids=choice.get("token_ids")
                if ids is None:
                    ids=[]
                if not isinstance(ids,list) or any(type(t)!=int for t in ids):
                    raise ValueError("expected native streaming token IDs")
                lo=len(row["tokens"])
                if ids:
                    events[i].append((lo+len(ids),now))
                row["tokens"].extend(ids)
                if ids:
                    row["arrivals_ns"].extend([None]*(len(ids)-1)+[now])
                if choice.get("finish_reason"):
                    row["finish"]=choice["finish_reason"]
    if save_outputs is not None:
        save_outputs(rows)
    if not done:
        raise ValueError("incomplete native stream")
    return _timing(rows, events, refs, warm, steps, allow_output_differences)


def recover_timing(rows, recorded_checks, refs, warm, steps, *, allow_output_differences=False):
    """Recover timing from the saved SSE rows and the post-[DONE] check receipt."""
    events={}
    for index,row in enumerate(rows):
        tokens,arrivals=row["tokens"],row["arrivals_ns"]
        if (not isinstance(tokens,list) or any(type(t) is not int or t<0 for t in tokens)
                or not isinstance(arrivals,list) or len(tokens)!=len(arrivals)
                or not arrivals or arrivals[-1] is None
                or any(t is not None and (type(t) is not int or t<0) for t in arrivals)):
            raise ValueError("invalid private SSE timing row")
        events[index]=[(i,t) for i,t in enumerate(arrivals,1) if t is not None]
    timing=_timing(rows,events,refs,warm,steps,allow_output_differences)
    if timing["output_comparison"]["per_request"]!=recorded_checks:
        raise ValueError("private SSE output differs from its completed stream check receipt")
    return timing


def _timing(rows,events,refs,warm,steps,allow_output_differences):
    if len(rows)!=len(refs) or any(len(r["tokens"])!=len(ref)-1 or r["finish"] not in ("stop","length")
                                  for r,ref in zip(rows,refs)):
        raise ValueError("native suffix or finish differs")
    comparison = output_summary(compare_outputs([row["tokens"] for row in rows], refs))
    if not allow_output_differences and not comparison["exact_match"]:
        raise ValueError("native suffix or finish differs")
    cadence=summarize(events,warm,steps)
    duration=cadence["whole_window_seconds"]
    return dict(client_cadence=cadence,batch=len(rows),warm_tokens=warm,intervals=steps,observed_tokens=len(rows)*steps,
                seconds=duration,client_decode_tokens_s=cadence["whole_window_tokens_s"],
                client_wave_tpot_ms=duration*1000/steps if duration is not None else None,
                frontier_ns=cadence["frontier_ns"],per_request=rows,updates_by_index=events,output_comparison=comparison)


def validate_profile(root,wave,warm,steps,*,tp=8):
    # First imported boundary has computed length L. Each later step advances by one.
    # Explicitly test EVERY measured ordinal, all ranks and actual request IDs.
    startup_counts=[]
    eager_warmup_counts=[]
    eager_tail_counts=[]
    for rank in range(tp):
        maps={}
        for path in root.glob(f"import-*-{rank}.json"):
            row=json.loads(path.read_bytes())
            maps[path.name.split("-")[1]]=row["tokens"]
        if len(maps)!=len(wave):
            raise ValueError("missing all-rank import evidence")
        target=set(range(warm-1,warm+steps))
        seen=[]
        expected_offset=0
        startup=0
        eager_warmup=0
        eager_tail=0
        for line in (root/f"graph-{rank}.jsonl").read_bytes().splitlines():
            row=json.loads(line)
            ids=set(row["progress"])
            if expected_offset==0 and ids and not ids.intersection(maps):
                startup+=1
                continue
            if not ids or ids-set(maps):
                raise ValueError("foreign or empty work entered the profiled decode wave")
            offsets={n-maps[r] for r,n in row["progress"].items()}
            if ids!=set(maps) or offsets!={expected_offset} or row["counts"]!=[1]*len(maps):
                raise ValueError("profiled wave contains prefill, partial batch, skew or interruption")
            full_graph=row["buckets"]==[len(maps)]
            if expected_offset in target:
                if not full_graph:
                    raise ValueError("measured window contains a non-full graph step")
                seen.append(expected_offset)
            elif not full_graph:
                if row["buckets"]!=[]:
                    raise ValueError("profiled wave contains an invalid graph bucket outside the measured window")
                if expected_offset<warm-1:
                    eager_warmup+=1
                else:
                    eager_tail+=1
            expected_offset+=1
        if seen!=sorted(target):
            raise ValueError("missing full-B consecutive profiled decode window")
        startup_counts.append(startup)
        eager_warmup_counts.append(eager_warmup)
        eager_tail_counts.append(eager_tail)
    return dict(startup_steps_excluded_per_rank=startup_counts,
                eager_warmup_steps_per_rank=eager_warmup_counts,eager_tail_steps_per_rank=eager_tail_counts)

def paired(clean,profiled):
    if clean.get("mode")!="clean" or profiled.get("mode")!="profiled":
        raise ValueError("need one clean run and its independent profiled twin")
    if not clean.get("pair_sha256") or clean["pair_sha256"]!=profiled["pair_sha256"]:
        raise ValueError("cohort, service command, references or timing window differs")
    a,b=clean["timing"],profiled["timing"]
    tp=clean["evidence"].get("tp",8)
    if (tp not in (4,8) or tp!=profiled["evidence"].get("tp",8) or a["batch"]!=b["batch"]
            or clean["evidence"]["rank_imports"]!=tp*a["batch"]
            or profiled["evidence"]["rank_imports"]!=tp*b["batch"]):
        raise ValueError("missing matched TP imports")
    if profiled["evidence"]["full_batch_graph_steps_per_rank"]<a["intervals"]+1:
        raise ValueError("inadequate profiled full-graph replay evidence")
    if clean["evidence"].get("staged_admission") is not None and (
            clean["evidence"].get("measured_graph_steps_per_rank")!=a["intervals"]
            or profiled["evidence"].get("staged_admission") is None):
        raise ValueError("inadequate staged clean and profiled full-graph replay evidence")
    return dict(pair_sha256=clean["pair_sha256"],actual_B_in_profiled_twin=b["batch"],
                clean_client_decode_tokens_s=a["client_decode_tokens_s"],
                clean_client_wave_tpot_ms=a["client_wave_tpot_ms"],client_cadence=a["client_cadence"],intervals=a["intervals"],
                clean_observed_tokens=a["observed_tokens"],clean_window_seconds=a["seconds"],
                producer_auxiliary_differences=clean.get("producer_auxiliary_differences",[]),
                output_comparison=dict(clean=clean.get("output_comparison"), profiled=profiled.get("output_comparison")),
                profiled_full_graph_steps_per_rank=profiled["evidence"]["full_batch_graph_steps_per_rank"])


if __name__=="__main__":
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description="Publish a clean decode window with its matched graph replay")
    p.add_argument("clean",type=Path)
    p.add_argument("profiled",type=Path)
    args=p.parse_args()
    print(json.dumps(paired(json.loads(args.clean.read_bytes()),json.loads(args.profiled.read_bytes())),indent=2))
