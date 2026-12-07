"""Inspect backup work between consecutive Graph replays; not a causal speedup estimate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import median

from benchmarks.nsys_pd_ordinals import analyze


def is_native_backup(name):
    # The pinned SGLang all-layer/per-layer D2H templates contain no "kv"
    # substring. Match the verified template family, not generic memcpy or
    # sparse-attention swap names.
    return "transfer_kernel_impl<" in name


def summarize(path, first, last):
    exact = analyze(path, first=first - 1, last=last, tp_size=4, batch=32)
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    names = dict(db.execute('SELECT id,value FROM StringIds'))
    kernels, by_correlation = defaultdict(list), defaultdict(list)
    for pid, corr, lo, hi, name, node in db.execute(
            'SELECT globalPid,correlationId,start,end,demangledName,graphNodeId '
            'FROM CUPTI_ACTIVITY_KIND_KERNEL'):
        row = lo, hi, names[name], node
        kernels[pid].append(row)
        by_correlation[pid, corr].append(row)
    db.close()
    by_rank = defaultdict(list)
    for row in exact['steps']:
        by_rank[row['rank']].append(row)
    records = []
    for rank, rows in by_rank.items():
        for previous, current in zip(rows, rows[1:]):
            pid = current['global_pid']
            before = by_correlation[pid, previous['graph_correlation_id']]
            now = by_correlation[pid, current['graph_correlation_id']]
            lo = max(x[1] for x in before)
            hi = min(x[0] for x in now)
            # GPU-clock intervals on a single rank. Attribution does not rely on
            # host API timestamps or on synchronized clocks across GPUs.
            between = [x for x in kernels[pid] if not x[3] and lo <= x[0] and x[1] <= hi]
            backup = [x for x in between if is_native_backup(x[2])]
            records.append(dict(rank=rank, step=current['ordinal'], gap_us=(hi - lo) / 1000,
                                nongraph_kernel_count=len(between), backup_kernel_count=len(backup),
                                backup_kernel_sum_us=sum(x[1]-x[0] for x in backup) / 1000,
                                backup_envelope_us=(max(x[1] for x in backup)-min(x[0] for x in backup))/1000
                                if backup else 0,
                                nongraph_kernel_names=dict(Counter(x[2] for x in between))))
    return dict(first=first, last=last, rows=records,
                semantics='Same-rank interval from previous Graph last kernel to next Graph first kernel. '
                          'Kernel sums and envelopes are descriptions, not removable critical-path time. '
                          'Only fully contained non-Graph kernels count; other stream overlap is not charged.',
                median_gap_us=median(x['gap_us'] for x in records),
                median_backup_kernel_sum_us=median(x['backup_kernel_sum_us'] for x in records),
                median_backup_envelope_us=median(x['backup_envelope_us'] for x in records),
                backup_count_histogram=dict(Counter(x['backup_kernel_count'] for x in records)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    p.add_argument('--first', type=int, required=True)
    p.add_argument('--last', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    with a.out.open('x') as f:
        json.dump(summarize(a.trace, a.first, a.last), f, indent=2)


if __name__ == '__main__':
    main()
