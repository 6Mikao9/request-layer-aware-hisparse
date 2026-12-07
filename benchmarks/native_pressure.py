"""Issue or score one common native-prefill, natural-EOS TP8 completion cohort."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen


def cohort(path, limits, budget):
    if budget < 1 or len(limits) != 2:
        raise ValueError("provide two live capacity readings and a positive output budget")
    raw = path.read_bytes()
    chosen = []
    remaining = [x["logical_token_slots"] for x in limits]
    for line in raw.splitlines():
        ids = json.loads(line)["input_ids"]
        if not ids or not all(type(t) is int and t >= 0 for t in ids):
            raise ValueError("invalid tokenized workload")
        total = len(ids) + budget
        costs = [math.ceil(total / x["page_size"]) * x["page_size"] for x in limits]
        if any(total > x["context_length"] for x in limits):
            continue
        if len(chosen) >= min(x["max_running_requests"] for x in limits):
            break
        if all(cost <= free for cost, free in zip(costs, remaining)):
            remaining = [free - cost for free, cost in zip(remaining, costs)]
            chosen.append(ids)
    if not chosen:
        raise ValueError("no request fits both reported capacities")
    return chosen


def score(directory, receipt, intervals=None):
    arms = []
    for rank in range(8):
        rows = [json.loads(line) for line in (directory / f"rank-{rank}.jsonl").read_bytes().splitlines()]
        arms.append([r for r in rows if receipt["start_ns"] <= r[0] <= r[1] <= receipt["end_ns"]])
    if not arms[0] or any([r[2:] for r in arm] != [r[2:] for r in arms[0]] for arm in arms):
        raise ValueError("missing or inconsistent TP8 forward evidence")
    best = []
    run = []
    for i, row in enumerate(arms[0]):
        if row[2] == receipt["requests"] and row[3] and row[4] > 0:
            run.append(i)
            if len(run) > len(best):
                best = run.copy()
        else:
            run = []
    if len(best) < 2:
        raise ValueError("no consecutive full-cohort pure decode graph window")
    if intervals is not None and len(best) <= intervals:
        raise ValueError("insufficient contiguous pure decode graph intervals for the declared window")
    first, last = best[0], best[-1] if intervals is None else best[intervals]
    # Same-rank start-to-start cadence includes scheduler gaps and avoids timing asynchronous GPU submission.
    elapsed = max((arm[last][0] - arm[first][0]) / 1e9 for arm in arms)
    return dict(actual_batch=receipt["requests"], intervals=last-first, seconds=elapsed,
                decode_tokens_per_second=(last-first)*receipt["requests"]/elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    send = sub.add_parser("send")
    for name in ("workload", "limits", "out"):
        send.add_argument("--"+name, type=Path, required=True)
    send.add_argument("--url", required=True)
    send.add_argument("--model", required=True)
    send.add_argument("--max-tokens", type=int, required=True)
    clean = sub.add_parser("compare-clean")
    clean.add_argument("runs", nargs=2, type=Path)
    compare = sub.add_parser("compare")
    compare.add_argument("runs", nargs=2, type=Path)
    compare.add_argument("--intervals", required=True, type=int)
    a = p.parse_args()
    if a.action == "compare-clean":
        results = []
        for path in a.runs:
            plan = json.loads((path/"launch.json").read_bytes())
            if plan["diagnostic"] or list(path.glob("rank-*.jsonl")):
                raise ValueError("clean run contains a worker probe")
            results.append(json.loads((path/"receipt.json").read_bytes()))
        if results[0]["payload_sha256"] != results[1]["payload_sha256"]:
            raise ValueError("different clean workloads")
        print(json.dumps([{key:r[key] for key in ("requests","completion_tokens","client_weighted_visible_tpot_ms",
                                                  "client_e2e_tokens_per_s")} for r in results], indent=2))
        return
    if a.action == "compare":
        if a.intervals < 1:
            p.error("positive common measurement window required")
        receipts = [json.loads((d/"receipt.json").read_bytes()) for d in a.runs]
        if receipts[0]["payload_sha256"] != receipts[1]["payload_sha256"]:
            raise ValueError("different input or sampling budget")
        print(json.dumps([score(d, r, a.intervals) for d, r in zip(a.runs, receipts)], indent=2))
        return
    prompts = cohort(a.workload, json.loads(a.limits.read_bytes()), a.max_tokens)
    body = dict(model=a.model, prompt=prompts, temperature=0, max_tokens=a.max_tokens,
                stream=True, n=1, stream_options={"include_usage": True})
    payload = json.dumps(body, separators=(",", ":")).encode()
    usage_total = None
    finished = {}
    first = {}
    last = {}
    chunk_counts = {}
    start = time.monotonic_ns()
    with urlopen(Request(a.url.rstrip("/")+"/v1/completions", payload,
                         {"Content-Type": "application/json"}), timeout=86400) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("usage"):
                usage_total = event["usage"]["completion_tokens"]
            for ch in event["choices"]:
                idx = ch["index"]
                if ch.get("text"):
                    now = time.monotonic_ns()
                    first.setdefault(idx, now)
                    last[idx] = now
                    chunk_counts[idx] = chunk_counts.get(idx, 0) + 1
                if ch.get("finish_reason") in ("length", "stop"):
                    finished[ch["index"]] = ch["finish_reason"]
    if set(finished) != set(range(len(prompts))):
        raise RuntimeError("incomplete streamed cohort")
    end = time.monotonic_ns()
    receipt = dict(payload_sha256=hashlib.sha256(payload).hexdigest(), requests=len(prompts),
                   start_ns=start, end_ns=end, finish_reasons=finished,
                   first_text_ns=first, last_text_ns=last, nonempty_chunks=chunk_counts, completion_tokens=usage_total)
    if type(usage_total) is int and usage_total > len(prompts) and len(first) == len(prompts):
        receipt["client_weighted_visible_tpot_ms"] = sum(last[i]-first[i] for i in first) / (usage_total-len(prompts)) / 1e6
        receipt["client_e2e_tokens_per_s"] = usage_total * 1e9 / (end-start)
    with (a.out/"receipt.json").open("x") as f:
        json.dump(receipt, f)


if __name__ == "__main__":
    main()
