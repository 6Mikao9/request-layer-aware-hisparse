"""Summarize a non-speculative virtual-PD closed-loop sweep from raw request events.

Input is one JSON document per run. See test_pd_closed_loop_summary.py for a complete
synthetic example. Supply comparison_id identifying the frozen workload, resource
budget, engine configuration and output policy shared across the sweep; arm, run_id,
offered_c, decode_gpus, time_unit (s/ms/us/ns), clock_domain, window=[start,end],
and sources (nonempty collector descriptions for arrival, admission, first_fresh,
finish, fresh_tokens). All timestamps must be mapped to that single monotonic clock.
Declare mode="closed_loop_virtual_pd", speculative=false. The complete request ledger
is in submission order, including failures and requests that cross either boundary.

Each request carries id, lane (0..C-1), predecessor (null on the lane's first
submission; otherwise the ID whose completion released that client), phase
(warmup/measure/cooldown), arrival (submitted to virtual D), admission (D admitted
it), first_fresh (first real D output, excluding restored P token), finish (terminal
completion observed), fresh_count, status (length/stop/error). Failed requests may
omit admission/first_fresh when the event never occurred. Supply fresh_times, one
timestamp per counted token, or last_fresh and an exact count. A count-only request
whose fresh-token span intersects a measurement boundary cannot be attributed.
Sources must describe actual token IDs/counts, not SSE chunk counts or offline clocks.

The half-open fixed window counts actual successful fresh tokens, including the
portion of crossing requests inside it. Warmup must finish by window start, cooldown
must start at/after window end. Latency uses measure-phase requests SUBMITTED inside
the window, followed to completion. Post-first-C excludes the first C submissions in
the complete run; p99 uses nearest rank. Mean TPOT averages per-request
(last_fresh-first_fresh)/(fresh_count-1) for successful requests with >=2 outputs.
The two SLOs use post-first-C p99 arrival-to-first-fresh and post-first-C mean TPOT.
Failed or empty window submissions disqualify the run. For SLO certification,
every client lane must span the measurement window from its first submission through
its final completion. Observed refill gaps and time-weighted outstanding concurrency
are reported so client think time remains visible. The highest passing measured C
requires every replicate at that C to pass. All D times exclude prefill.

Invocation: python -m benchmarks.pd_closed_loop_summary RUN.json [RUN2.json ...]
--first-p99-ms X --mean-tpot-ms Y. These measurements adapt the closed-loop load
definition and startup-wave exclusion in https://arxiv.org/html/2610.13708v1
(section 4.1, table 2) to virtual PD. They do not measure end-to-end TTFT.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def stats(values):
    if not values:
        return {"n": 0, "mean_ms": None, "p99_ms": None}
    return {"n": len(values), "mean_ms": fmean(values),
            "p99_ms": sorted(values)[math.ceil(.99*len(values))-1]}


def summarize(run, first_p99_ms, mean_tpot_ms):
    require(run["mode"] == "closed_loop_virtual_pd" and run["speculative"] is False,
            "requires non-speculative virtual-PD closed-loop evidence")
    require(all(isinstance(run[k], str) and run[k].strip()
                for k in ("run_id", "comparison_id", "arm", "clock_domain")), "missing run identity or clock")
    require(all(isinstance(run["sources"].get(k), str) and run["sources"][k].strip()
                for k in ("arrival", "admission", "first_fresh", "finish", "fresh_tokens")), "missing event source")
    scale = {"ns": 1e-6, "us": .001, "ms": 1, "s": 1000}.get(run["time_unit"])
    c, gpus = run["offered_c"], run["decode_gpus"]
    lo, hi = run["window"]
    require(scale and all(finite(x) for x in (lo, hi)) and lo < hi and
            all(type(x) is int and x > 0 for x in (c, gpus)), "invalid time unit, window, C or GPU count")
    require(all(finite(x) and x > 0 for x in (first_p99_ms,mean_tpot_ms)), "invalid latency SLO")
    lanes = {}
    seen = set()
    post = []
    all_latencies = []
    gaps = []
    offered = failures = tokens = failed_tokens = post_offered = 0
    active_duration = 0
    first_finishes = []
    lane_starts = {}
    previous_arrival = -math.inf
    for index, r in enumerate(run["requests"]):
        lane, rid = r["lane"], r["id"]
        require(type(lane) is int and 0 <= lane < c and isinstance(rid,str) and rid and rid not in seen,
                "invalid lane or repeated request ID")
        seen.add(rid)
        arrival, end = r["arrival"], r["finish"]
        admit, first = r.get("admission"), r.get("first_fresh")
        count, status, phase = r["fresh_count"], r["status"], r["phase"]
        require(all(finite(x) for x in (arrival,end)) and previous_arrival <= arrival <= end and
                type(count) is int and count >= 0 and phase in ("warmup","measure","cooldown")
                and status in ("stop","length","error"), "invalid request ledger")
        previous_arrival = arrival
        if index<c:
            lane_starts[lane]=arrival
            first_finishes.append(end)
            if index==c-1:
                require(arrival<min(first_finishes),"initial wave never reached offered C")
        active_duration += max(0, min(end,hi)-max(arrival,lo))
        require((phase != "warmup" or end <= lo) and (phase != "cooldown" or arrival >= hi),
                "warmup or cooldown overlaps measurement")
        prev = lanes.get(lane)
        require((prev is None) == (index < c) and r["predecessor"] == (prev["id"] if prev else None)
                and (prev is None or prev["finish"] <= arrival), "invalid closed-loop replenishment")
        if prev:
            gaps.append((arrival - prev["finish"])*scale)
        lanes[lane] = r
        require((admit is None and status=="error" or finite(admit) and arrival<=admit<=end)
                and (count==0 and first is None or count>0 and finite(first) and admit is not None
                     and admit<=first<=end), "invalid D admission or first fresh token")
        times = r.get("fresh_times")
        if times is not None:
            require(isinstance(times,list) and len(times)==count and all(finite(t) for t in times)
                    and times==sorted(times) and (not times or times[0]==first and times[-1]<=end),
                    "invalid per-token evidence")
            last = times[-1] if times else None
            require("last_fresh" not in r or r["last_fresh"]==last,"last token evidence disagrees")
            inside = sum(lo<=t<hi for t in times)
        elif count:
            last = r["last_fresh"]
            require(finite(last) and first<=last<=end and (count>1 or first==last), "invalid last fresh token")
            if last<lo or first>=hi:
                inside=0
            else:
                require(lo<=first and last<hi, "crossing token span needs per-token timestamps")
                inside=count
        else:
            inside=0
            last=None
        if phase=="measure":
            if status=="error":
                failed_tokens+=inside
            else:
                tokens+=inside
        if phase=="measure" and lo<=arrival<hi:
            offered+=1
            post_offered+=int(index>=c)
            if status=="error" or not count:
                failures+=1
            if status!="error" and count:
                lat=((admit-arrival)*scale,(first-admit)*scale,(first-arrival)*scale,
                     (last-first)*scale/(count-1) if count>=2 else None)
                all_latencies.append(lat)
                if index>=c:
                    post.append(lat)
    require(len(lanes)==c and gaps and post_offered, "need replenished post-first-C measurement, not a single wave")
    def distribution(rows):
        return {key: stats([row[i] for row in rows if row[i] is not None])
                for i,key in enumerate(("arrival_to_admission","admission_to_first_fresh",
                                        "arrival_to_first_fresh","request_tpot"))}
    covered=all(lane_starts[i]<=lo and r["finish"]>=hi for i,r in lanes.items())
    p=distribution(post)
    mean=p["request_tpot"]["mean_ms"]
    elapsed_s=(hi-lo)*scale/1000
    return dict(run_id=run["run_id"],comparison_id=run["comparison_id"],arm=run["arm"],offered_c=c,
                decode_gpus=gpus,clock_domain=run["clock_domain"],sources=run["sources"],
                window=run["window"],time_unit=run["time_unit"],window_seconds=elapsed_s,
                measured_submissions=offered,failed_or_no_output_submissions=failures,post_first_c_submissions=post_offered,
                all_offered_lanes_span_window=covered, mean_observed_outstanding_in_window=active_duration/(hi-lo),latency=distribution(all_latencies),
                post_first_c=p,observed_refill_gap=stats(gaps),fresh_tokens_in_window=tokens,
                failed_fresh_tokens_in_window=failed_tokens,output_tokens_per_second_per_d_gpu=tokens/elapsed_s/gpus,
                passes_dual_slo=bool(covered and not failures and mean is not None and mean<=mean_tpot_ms and
                                     p["arrival_to_first_fresh"]["p99_ms"]<=first_p99_ms))


def sweep(runs, first_p99_ms, mean_tpot_ms):
    rows=[summarize(r,first_p99_ms,mean_tpot_ms) for r in runs]
    require(rows and len({r["run_id"] for r in rows})==len(rows) and
            len({(r["comparison_id"],r["decode_gpus"]) for r in rows})==1, "incomparable runs or duplicate run")
    arms={}
    for arm in sorted({r["arm"] for r in rows}):
        subset=[r for r in rows if r["arm"]==arm]
        tested=sorted({r["offered_c"] for r in subset})
        passing=[c for c in tested if all(r["passes_dual_slo"] for r in subset if r["offered_c"]==c)]
        arms[arm]=dict(tested_c=tested,passing_c=passing,max_observed_passing_c=max(passing,default=None),
                       highest_tested_passes=tested[-1] in passing)
    return dict(first_p99_slo_ms=first_p99_ms,mean_tpot_slo_ms=mean_tpot_ms,runs=rows,arms=arms)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run",nargs="+",type=Path)
    parser.add_argument("--first-p99-ms",type=float,required=True)
    parser.add_argument("--mean-tpot-ms",type=float,required=True)
    args=parser.parse_args()
    print(json.dumps(sweep([json.loads(p.read_bytes()) for p in args.run],args.first_p99_ms,args.mean_tpot_ms),indent=2))
