"""Diagnostic-only r29 native P boundary probes. JSON contains token/row hashes and margins."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from urllib.request import Request,urlopen

from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_hma_ssd import NativeRows
from benchmarks.vllm_hma_geometry import MINIMAX,registered_tensor


def compare_sealed(root, rank, rows, prompt_hash, prompt_length):
    """Stream one repeated live request against the original rank files in logical row order."""
    import numpy as np
    directory = root / f"rank-{rank}"
    receipt = json.loads((directory / "receipt.json").read_bytes())
    ident = receipt["identity"]
    if (receipt["rank"] != rank or ident["input_ids_sha256"] != prompt_hash
            or ident["prompt_tokens"] != prompt_length or set(receipt["regions"]) !=
            {f"{field}-{layer}" for field, layer in rows}):
        raise ValueError("original rank receipt does not match repeated input")
    result = {}
    for (field, layer), (view, slots) in rows.items():
        name = f"{field}-{layer}"
        width, expected = receipt["regions"][name]
        if width != view.shape[1] or len(slots) != prompt_length:
            raise ValueError("different original/repeat KV geometry")
        blocks = differing_bytes = differing_rows = 0
        hasher = hashlib.sha256()
        with (directory / name).open("rb") as f:
            for lo in range(0, len(slots), 512):
                live = view[slots[lo:lo+512]]
                original = f.read(live.nbytes)
                if len(original) != live.nbytes:
                    raise ValueError("short original KV")
                hasher.update(original)
                delta = live != np.frombuffer(original, np.uint8).reshape(live.shape)
                n = int(delta.sum())
                blocks += int(n != 0)
                differing_bytes += n
                differing_rows += int(delta.any(axis=1).sum())
            if f.read(1) or hasher.hexdigest() != expected:
                raise ValueError("original KV failed sealed content hash")
        result[name] = dict(changed_chunks=blocks, changed_rows=differing_rows, changed_bytes=differing_bytes)
    return result


class PairTrace:
    def __init__(self, root, target, rank):
        self.root, self.target, self.rank = root, target, rank
        self.rounds, self.pending = {}, {}

    def before(self, worker, caches, output):
        self.pending.clear()
        progress = dict(zip(output.scheduled_cached_reqs.req_ids, output.scheduled_cached_reqs.num_computed_tokens))
        for req in output.scheduled_new_reqs:
            if (req.prompt_token_ids and ids_hash(req.prompt_token_ids) == self.target
                    and req.req_id not in self.rounds and len(self.rounds) < 2):
                self.rounds[req.req_id] = (len(self.rounds), len(req.prompt_token_ids))
            progress[req.req_id] = req.num_computed_tokens
        for rid, (repeat, length) in self.rounds.items():
            count = output.num_scheduled_tokens.get(rid)
            if not count:
                continue
            done = progress[rid]
            if done + count == length:
                self.pending[rid] = (repeat, 0)
            elif done == length and count == 1:
                self.pending[rid] = (repeat, 1)
                if repeat:
                    from benchmarks.vllm_hma_producer import registered_rows
                    rows, layout = registered_rows(worker, caches, worker.req_states.req_id_to_index[rid], length)
                    directory = self.root / self.target
                    receipt = json.loads((directory / f"rank-{self.rank}/receipt.json").read_bytes())
                    if receipt["identity"]["runtime_layout_sha256"] != layout:
                        raise ValueError("different repeat KV layout")
                    result = compare_sealed(directory, self.rank, rows, self.target, length)
                    with (self.root / f"repeat-kv-rank-{self.rank}.private.json").open("x") as f:
                        json.dump(result, f)

    def sample(self, sampler, logits, batch, hidden, global_batch):
        import torch
        # Map via the request-state slot because local sampler rows may be owner-sharded.
        slots = {int(global_batch.idx_mapping_np[j]): (j, rid)
                 for j, rid in enumerate(global_batch.req_ids[:global_batch.num_reqs]) if rid in self.pending}
        matched = [(i, *slots[int(slot)]) for i, slot in enumerate(batch.idx_mapping_np[:batch.num_reqs])
                   if int(slot) in slots]
        captures = []
        for i, j, rid in matched:
            if batch.req_ids[i] != rid:
                raise ValueError("owner slot and native request ID disagree")
            if batch.num_draft_tokens or logits.shape[0] < batch.num_reqs:
                raise ValueError("diagnostic requires one sampler row per native request")
            # Capture input bytes before the original sampler can change them in place.
            captures.append((i, j, rid, logits[i].detach().clone(),
                             hidden[global_batch.logits_indices[j]].detach().clone()))
        out = sampler(logits, batch)
        for i, j, rid, vec, h in captures:
            repeat, k = self.pending[rid]
            top = torch.topk(vec.float(), 2)
            scores = top.values.tolist()
            actual = int(out.sampled_token_ids[i, 0].item())
            record = dict(round=repeat, ordinal=k, request_id=rid, request_instance=ids_hash(list(rid.encode())),
                          rank=self.rank, request_index=j, sampler_index=i,
                          top_two_ids=top.indices.tolist(), top_two_scores=scores, margin=scores[0]-scores[1],
                          actual=actual, actual_score=float(vec[actual].item()), logits_sha256=hashlib.sha256(vec.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                          hidden_sha256=hashlib.sha256(h.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
            with (self.root / f"native-sampler-rank-{self.rank}.private.jsonl").open("a") as f:
                f.write(json.dumps(record)+"\n")
        return out


def install_pair_sampler(module, trace):
    # The owner-local logits exist only inside sample() after any TP all-to-all.
    import inspect
    import textwrap
    original = module.GPUModelRunner.sample
    if hashlib.sha256(Path(inspect.getfile(original)).read_bytes()).hexdigest() != "1bdfc0bda04e8377787ec0541d7e15ed8a58ebaaf4ebab0760aaf57a071e09c9":
        raise ValueError("unrecognized r29 native V2 sampler")
    sharder = Path(inspect.getfile(original)).parent / "sample/batch_shard.py"
    if hashlib.sha256(sharder.read_bytes()).hexdigest() != "c30274a3a04e6a03e89be9cd7c62de602b1aba4d412f64540ab6201036de3928":
        raise ValueError("unrecognized native sharded-sampler row mapping")
    source = textwrap.dedent(inspect.getsource(original))
    site = "sampler_output = self.sampler(logits, input_batch)"
    if source.count(site) != 1:
        raise ValueError("unrecognized native sampler dispatch")
    source = source.replace(site, "sampler_output = _pair_sample(self.sampler, logits, input_batch, hidden_states, global_input_batch)")
    ns = dict(original.__globals__, _pair_sample=trace.sample)
    exec(compile(source, original.__code__.co_filename, "exec", flags=__import__("__future__").annotations.compiler_flag), ns)
    module.GPUModelRunner.sample = ns["sample"]


def sample_rows(worker,caches,idx,n):
    groups=[]
    for gi,g in enumerate(worker.kv_cache_config.kv_cache_groups):
        role="main" if type(g.kv_cache_spec).__name__=="HiSparseResidentSpec" else (
            "index" if g.role.value=="hisparse_indexer" else None)
        if role is None:
            continue
        size=int(worker.block_tables.kernel_block_sizes[gi])
        count=(n+size-1)//size
        pages=worker.block_tables.block_tables[gi].gpu[idx,:count].tolist()
        positions=sorted({0,min(size-1,n-1),min(size,n-1),n-1})
        minimum=worker.block_tables.blocks_per_kv_block[gi]
        if len(pages)!=count or len(set(pages))!=count or min(pages)<minimum:
            raise ValueError("nonresident or aliased boundary page")
        slots=[pages[pos//size]*size+pos%size for pos in positions]
        samples={}
        for name in g.layer_names:
            layer=int(re.search(r"(?:^|\.)layers\.(\d+)\.",name)[1])
            if layer in (0,30,59):
                tensor,width=registered_tensor(caches[name],role,size,MINIMAX)
                samples[layer]=hashlib.sha256(NativeRows(tensor,width)[slots].tobytes()).hexdigest()
        groups.append(dict(group=gi,role=role,page_hash=ids_hash(pages),page_tokens=size,
                           positions=positions,layer_sample_hash=samples))
    return groups


def observe(path,known,worker,caches,output):
    for rid in output.finished_req_ids:
        known.pop(rid,None)
    progress={}
    for req in output.scheduled_new_reqs:
        if req.prompt_token_ids:
            known[req.req_id]=(ids_hash(req.prompt_token_ids),len(req.prompt_token_ids))
            progress[req.req_id]=req.num_computed_tokens
    cached=output.scheduled_cached_reqs
    progress.update(zip(cached.req_ids,cached.num_computed_tokens))
    rows=[]
    for rid,count in output.num_scheduled_tokens.items():
        if rid not in known:
            continue
        key,n=known[rid]
        done=progress[rid]
        row=dict(request_instance=ids_hash(list(rid.encode())),prompt_hash=key,computed=done,count=count,
                 prompt_length=n,resumed=rid in cached.resumed_req_ids)
        if done==n and count==1:
            idx=worker.req_states.req_id_to_index[rid]
            row.update(slot=idx,first_token=int(worker.req_states.last_sampled_tokens[idx,0].item()),
                       history_token=int(worker.req_states.all_token_ids.gpu[idx,n].item()),
                       groups=sample_rows(worker,caches,idx,n))
        rows.append(row)
    if any(r["computed"]<=r["prompt_length"] for r in rows):
        with path.open("a") as f:
            f.write(json.dumps(dict(requests=rows,scheduled_tokens=output.total_num_scheduled_tokens))+"\n")


def probe(url,model,prompts,count):
    body=dict(model=model,prompt=prompts,temperature=0,max_tokens=count,ignore_eos=True,
              logprobs=2,return_tokens_as_token_ids=True,return_token_ids=True)
    with urlopen(Request(url.rstrip("/")+"/v1/completions",json.dumps(body).encode(),
                         {"Content-Type":"application/json"}),timeout=3600) as response:
        data=json.load(response)
    choices=sorted(data["choices"],key=lambda c:c["index"])
    if [c["index"] for c in choices]!=list(range(len(prompts))):
        raise ValueError("unmatched diagnostic choices")
    out=[]
    for ids,c in zip(prompts,choices):
        if c.get("prompt_token_ids")!=ids or len(c["token_ids"])!=count or c["finish_reason"]!="length":
            raise ValueError("diagnostic input or output mismatch")
        top=sorted(c["logprobs"]["top_logprobs"][0].items(),key=lambda x:-x[1])[:2]
        if (len(top)!=2 or not all(re.fullmatch(r"token_id:\d+",k) and math.isfinite(v) for k,v in top)
                or f"token_id:{c['token_ids'][0]}" not in [k for k,_ in top if _==top[0][1]]):
            raise ValueError("missing boundary top two logprobs")
        out.append(dict(input_hash=ids_hash(ids),first_token=c["token_ids"][0],
                        top_two=top,top_margin=top[0][1]-top[1][1],output_hash=ids_hash(c["token_ids"])))
    return dict(response_id=data["id"],choices=out)


def diagnose(out,url,model,prompts,k,expected,observed,budget):
    if not 0<=k<min(len(expected),len(observed)) or expected[:k]!=observed[:k] or expected[k]==observed[k]:
        raise ValueError("invalid divergence position")
    prompts=[prompts[0]+expected[:k],*prompts[1:]]
    with out.open("x") as f:
        for label,inputs in (("original",prompts),("repeat",prompts),("reverse",list(reversed(prompts))),
                             ("target-alone",[prompts[0]])):
            result=probe(url,model,inputs,budget)
            f.write(json.dumps(dict(run=label,teacher_forced_common_prefix=k,
                                    divergent_candidates=[expected[k],observed[k]],budget=budget,**result))+"\n")
            f.flush()


def summary(base):
    """Shareable counts/booleans; never expose token IDs, prompts, physical addresses or digests."""
    paired=json.loads((base/"batch-0-original-control.private.json").read_bytes())
    key=paired["prompt_hashes"][0]
    result=dict(matched_prefix_matrix=paired["matched_prefix"],
                original_boundary_equals_own_repeat=[a==b for a,b in zip(paired["original_boundary"],
                                                                          paired["repeated_boundary"])],
                ranks=[])
    for rank in range(4):
        rounds={}
        for line in (base/f"boundary-rank-{rank}.private.jsonl").read_bytes().splitlines():
            rows=json.loads(line)["requests"]
            for row in rows:
                if row["prompt_hash"]!=key:
                    continue
                inst=row["request_instance"]
                run=rounds.setdefault(inst,dict(steps=[]))
                if row["computed"]<=row["prompt_length"]:
                    run["steps"].append([(r["prompt_hash"],r["computed"],r["count"]) for r in rows])
                if "groups" in row:
                    run["boundary"]=row
        if len(rounds)<2:
            raise ValueError("missing original and repeated boundary")
        first,second=list(rounds.values())[:2]
        a,b=first["boundary"],second["boundary"]
        def selected(row,field):
            return [(g["group"],g["role"],g[field]) for g in row["groups"]]
        result["ranks"].append(dict(rank=rank,same_prefill_and_boundary_schedule=first["steps"]==second["steps"],
                                    same_slot=a["slot"]==b["slot"],
                                    same_physical_page_tables=selected(a,"page_hash")==selected(b,"page_hash"),
                                    same_sampled_layer_bytes=selected(a,"layer_sample_hash")==selected(b,"layer_sample_hash"),
                                    same_native_boundary=a["first_token"]==b["first_token"],
                                    history_agrees_both=all(x["first_token"]==x["history_token"] for x in (a,b))))
    samples = list(base.glob("native-sampler-rank-*.private.jsonl"))
    comparisons = list(base.glob("repeat-kv-rank-*.private.json"))
    if samples or comparisons:
        native = {}
        for path in samples:
            for line in path.read_bytes().splitlines():
                r = json.loads(line)
                native.setdefault((r["round"], r["ordinal"]), []).append(r)
        if set(native) != {(i, k) for i in (0, 1) for k in (0, 1)} or len(comparisons) != 4:
            raise ValueError("incomplete original/repeat native sampler or TP4 full KV evidence")
        result["actual_native_sampler"] = []
        for k in (0, 1):
            pair = [native[i, k] for i in (0, 1)]
            def values(rows, field):
                return {r[field] for r in rows}
            result["actual_native_sampler"].append(dict(
                ordinal=k, observed_ranks=[[r["rank"] for r in rows] for rows in pair],
                greedy_tokens_equal=values(pair[0],"actual")==values(pair[1],"actual"),
                hidden_bytes_equal=values(pair[0],"hidden_sha256")==values(pair[1],"hidden_sha256"),
                logits_bytes_equal=values(pair[0],"logits_sha256")==values(pair[1],"logits_sha256"),
                margins=[[r["margin"] for r in rows] for rows in pair],
                sampled_top1_or_exact_tie=all(r["actual_score"] == r["top_two_scores"][0]
                    for rows in pair for r in rows)))
        result["repeat_kv_changed_rows_per_rank"] = [
            sum(v["changed_rows"] for v in json.loads((base/f"repeat-kv-rank-{i}.private.json").read_bytes()).values())
            for i in range(4)]
    diag=base/"first-divergence-diagnostic.private.jsonl"
    if diag.exists():
        result["top_two_logprob_margins_by_choice"]={row["run"]:[c["top_margin"] for c in row["choices"]]
                                                    for row in map(json.loads,diag.read_bytes().splitlines())}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture",type=Path,required=True)
    parser.add_argument("--summary",action="store_true",help="read existing traces and print a shareable summary")
    parser.add_argument("--served-model")
    parser.add_argument("--url")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--tokens",type=int,choices=(1,513),default=1)
    args=parser.parse_args()
    if args.summary:
        print(json.dumps(summary(args.capture),indent=2))
        return
    if not (args.served_model and args.url and args.out):
        parser.error("live diagnostic requires --url --served-model --out")
    os.umask(0o077)
    entries=json.loads((args.capture/"planned-cohort.json").read_bytes())
    launch=json.loads((args.capture/"launch.json").read_bytes())
    if "--no-enable-prefix-caching" not in launch["command"]:
        raise ValueError("requires a native P plan with prefix caching disabled")
    batch=launch["producer_batch_size"]
    prompts=[json.loads(Path(e["input_ids"]).read_bytes()) for e in entries[:batch]]
    mismatch=json.loads((Path(entries[0]["capture"])/"native-reference-mismatch.private.json").read_bytes())
    k=mismatch["matched_prefix"]
    expected,observed=mismatch["expected"],mismatch["observed"]
    diagnose(args.out,args.url,args.served_model,prompts,k,expected,observed,args.tokens)


if __name__=="__main__":
    main()
