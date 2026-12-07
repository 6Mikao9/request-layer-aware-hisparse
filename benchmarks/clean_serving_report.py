"""Compare two clean open-loop serving reports and their separately sampled telemetry."""
import argparse
import csv
import json
import math
from pathlib import Path
import re

from benchmarks.compare_runs import quantile
from benchmarks.saturated_service import summarize


RUNNING = re.compile(r"(?:\bRunning\s*:|#running-req\s*:)\s*(\d+)\b", re.I)


def gpu_peaks(path, columns=None):
    """Headerless CSV needs an explicit column order to avoid guessing rank or units."""
    peaks = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.reader(f)
            names = columns.split(",") if columns else next(reader, [])
            names = [v.strip().split("[")[0].strip() for v in names]
            if not {"index", "memory.used"} <= set(names):
                return peaks
            for row in reader:
                try:
                    index = int(row[names.index("index")])
                    used = float(row[names.index("memory.used")].strip().split()[0])
                except (ValueError, IndexError):
                    continue
                if index >= 0 and math.isfinite(used) and used >= 0:
                    peaks[index] = max(peaks.get(index, 0), used)
    return peaks


def arm(paths, expected, columns, rank_gpus):
    serving, gpu, log = map(Path, paths)
    report = json.loads(serving.read_bytes())
    plan, rows = report["plan"], report["records"]
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows) or not rows:
        raise ValueError("expected distinct nonempty request IDs")
    summary = summarize(rows, plan["ttft_slo"], plan["tpot_slo"])
    counts = summary["finish_counts"]
    counts_ok = counts["length"] + counts["stop"]
    peaks = gpu_peaks(gpu, columns)
    samples = 0
    peak = None
    if log.is_file():
        with log.open(errors="replace", encoding="utf8") as f:
            for line in f:
                for match in RUNNING.finditer(line):
                    peak = max(peak or 0, int(match[1]))
                    samples += 1
    gaps = []
    if report.get("launch", {}).get("diagnostic") is not False:
        gaps.append("missing clean launch evidence")
    if len(peaks) != expected:
        gaps.append("incomplete GPU index coverage")
    if not samples:
        gaps.append("no scheduler running-count samples")
    rank_peaks = None
    if rank_gpus is None:
        gaps.append("missing rank-to-GPU mapping")
    else:
        if len(rank_gpus) != expected or len(set(rank_gpus)) != expected:
            raise ValueError("rank mapping must list one distinct GPU index per rank")
        rank_peaks = {rank: peaks.get(gpu_id) for rank, gpu_id in enumerate(rank_gpus)}
        if None in rank_peaks.values():
            gaps.append("missing mapped rank HBM sample")
    return report, index, dict(**summary, success_fraction=counts_ok/len(rows),
        natural_stop_fraction=counts["stop"]/len(rows), completed_req_s=counts_ok/summary["duration_s"],
        natural_stop_req_s=counts["stop"]/summary["duration_s"], running_log_samples=samples,
        sampled_peak_running=peak, gpu_index_peak_used_mib=peaks, rank_peak_used_mib=rank_peaks, evidence_gaps=gaps)


def compare(left, right, expected=8, columns=None, left_rank_gpus=None, right_rank_gpus=None):
    a = arm(left, expected, columns, left_rank_gpus)
    b = arm(right, expected, columns, right_rank_gpus)
    plans = [item[0]["plan"] for item in (a,b)]
    gaps = []
    for k in ("gpu_budget","host_budget"):
        if not plans[0].get(k) or plans[0].get(k) != plans[1].get(k):
            gaps.append(f"missing or unequal {k} declaration")
    if plans[0] != plans[1]:
        gaps.append("different replay plans")
    if not plans[0].get("workload_sha256") or set(a[1]) != set(b[1]):
        gaps.append("missing workload identity or differing request IDs")
    paired = {}
    for uid in sorted(a[1].keys() & b[1].keys()):
        x,y = a[1][uid], b[1][uid]
        if (x["finish"] in ("stop","length") and y["finish"] in ("stop","length")
                and x["tpot_s"] is not None and y["tpot_s"] is not None):
            paired[uid] = (y["tpot_s"]-x["tpot_s"])*1000
    values = sorted(paired.values())
    return dict(left=a[2], right=b[2], comparison_gaps=gaps,
                actual_equal_budget_verified=False,
                scope="Budget labels are declarations. Scheduler and GPU peaks span the supplied files; GPU indices require rank mapping.",
                paired_right_minus_left_tpot_ms=dict(n=len(values), per_request=paired,
                    p50=quantile(values,.50) if values else None, p95=quantile(values,.95) if values else None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("left","right"):
        p.add_argument("--"+name, nargs=3, required=True, metavar=("SERVING_JSON","GPU_CSV","SERVER_LOG"))
        p.add_argument("--"+name+"-rank-gpus", nargs="+", type=int,
                       help="physical GPU indices in TP rank order, from the launch mapping")
    p.add_argument("--expected-gpus",type=int,default=8)
    p.add_argument("--gpu-columns",help="headerless column names in order, e.g. timestamp,index,memory.used,memory.total (MiB)")
    args = p.parse_args()
    print(json.dumps(compare(args.left,args.right,args.expected_gpus,args.gpu_columns,args.left_rank_gpus,args.right_rank_gpus),indent=2))


if __name__ == "__main__":
    main()
