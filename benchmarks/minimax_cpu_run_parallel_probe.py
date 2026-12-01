"""Concurrent CPU main-KV run-copy microbenchmark on a single NUMA node."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing as mp
import os
from queue import Empty
import statistics
import time


HEAD_DIM = 128
GUARD = -1


def runs(rows, count):
    if not 2 <= count <= rows:
        raise ValueError("need at least two nonempty disjoint runs")
    result = []
    destination = 1
    for i in range(count):
        first, end = i * rows // count, (i + 1) * rows // count
        length = end - first
        result.append((first, destination, length))
        destination += length + 1
    return result, destination


def order(widths, repetitions):
    sequence = []
    for rep in range(repetitions):
        alternatives = widths[1:] if rep % 2 == 0 else widths[:0:-1]
        for width in alternatives:
            sequence.extend((1, width, width, 1) if rep % 2 == 0 else (width, 1, 1, width))
        if not alternatives:
            sequence.append(1)
    return sequence


def _digest(bits):
    return hashlib.sha256(memoryview(bits.view(-1).numpy())).digest()


def _worker(rank, args, sequence, barrier, output):
    try:
        import torch

        torch.set_num_threads(1)
        plan, capacity = runs(args.rows, args.runs)
        source = torch.empty((args.layers, 2, args.rows, HEAD_DIM), dtype=torch.bfloat16)
        target = torch.empty((args.layers, 2, capacity, HEAD_DIM), dtype=torch.bfloat16)
        bits = source.view(torch.int16)
        row_bits = torch.arange(args.rows, dtype=torch.int32).unsqueeze(1) * 257
        col_bits = torch.arange(HEAD_DIM, dtype=torch.int32) * 31
        for layer in range(args.layers):
            for part in range(2):
                bits[layer, part].copy_((row_bits + col_bits + rank * 97 + layer * 13 + part * 7) % 32767)
        original = _digest(bits)

        def copy_layers(first, stop):
            for layer in range(first, stop):
                for part in range(2):
                    for src, dst, length in plan:
                        target[layer, part].narrow(0, dst, length).copy_(
                            source[layer, part].narrow(0, src, length))

        def verify():
            if _digest(bits) != original:
                raise ValueError("source bytes changed")
            target_bits = target.view(torch.int16)
            cursor = 0
            for src, dst, length in plan:
                if (not bool((target_bits[:, :, cursor:dst] == GUARD).all())
                        or not torch.equal(target_bits[:, :, dst:dst+length], bits[:, :, src:src+length])):
                    raise ValueError("target payload or guard differs")
                cursor = dst + length
            if not bool((target_bits[:, :, cursor:] == GUARD).all()):
                raise ValueError("tail guard differs")

        def once(width, pools):
            if width == 1:
                copy_layers(0, args.layers)
            else:
                futures = [pools[width].submit(copy_layers, start * args.layers // width,
                                               (start + 1) * args.layers // width) for start in range(width)]
                for future in futures:
                    future.result()

        with ExitStack() as stack:
            pools = {width: stack.enter_context(ThreadPoolExecutor(max_workers=width))
                     for width in args.widths if width > 1}
            for width in args.widths:
                for _ in range(args.warmup):
                    target.view(torch.int16).fill_(GUARD)
                    barrier.wait(args.timeout)
                    once(width, pools)
                    barrier.wait(args.timeout)
                    verify()
            records = []
            for width in sequence:
                target.view(torch.int16).fill_(GUARD)
                barrier.wait(args.timeout)
                start = time.perf_counter_ns()
                once(width, pools)
                end = time.perf_counter_ns()
                barrier.wait(args.timeout)
                verify()
                records.append((start, end))
        affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        output.put((rank, records, affinity, None))
    except BaseException as error:
        barrier.abort()
        output.put((rank, None, None, f"{type(error).__name__}: {error}"))


def _summarize(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values))


def run(args):
    if (args.widths != sorted(set(args.widths)) or not args.widths or args.widths[0] != 1
            or args.widths[-1] > args.layers or args.repeats < 1 or args.warmup < 1
            or args.ranks < 1 or args.timeout <= 0 or args.total_timeout <= 0):
        raise ValueError("invalid rank, layer, width, repetition or timeout configuration")
    runs(args.rows, args.runs)
    sequence = order(args.widths, args.repeats)
    context = mp.get_context("spawn")
    barrier, queue = context.Barrier(args.ranks), context.Queue()
    processes, traces, affinity = [], {}, {}
    deadline = time.monotonic() + args.total_timeout
    try:
        for rank in range(args.ranks):
            process = context.Process(target=_worker, args=(rank, args, sequence, barrier, queue))
            process.start()
            processes.append(process)
        while len(traces) < args.ranks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("CPU copy workers exceeded the total probe deadline")
            try:
                rank, records, cpus, error = queue.get(timeout=min(1.0, remaining))
            except Empty:
                if any(process.exitcode not in (0, None) for process in processes):
                    raise RuntimeError("a CPU copy worker exited without a receipt") from None
                continue
            if error or rank in traces or len(records) != len(sequence):
                raise RuntimeError(f"rank {rank}: {error or 'invalid timing receipt'}")
            traces[rank], affinity[rank] = records, cpus
    finally:
        barrier.abort()
        for process in processes:
            process.join(1)
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join()
        queue.close()

    payload = args.layers * 2 * args.rows * HEAD_DIM * 2
    reports = []
    for width in args.widths:
        group = [i for i, item in enumerate(sequence) if item == width]
        by_rank = [[(traces[r][i][1] - traces[r][i][0]) / 1e6 for i in group]
                   for r in range(args.ranks)]
        makespan = [max(traces[r][i][1] for r in traces) - min(traces[r][i][0] for r in traces)
                    for i in group]
        reports.append(dict(width=width, samples=len(group),
                            rank_ms=[_summarize(values) for values in by_rank],
                            slowest_rank_ms=_summarize([max(values) for values in zip(*by_rank)]),
                            total_payload_GB_s=_summarize([args.ranks * payload / ns for ns in makespan])))
    return dict(schema="minimax-cpu-run-parallel-probe-v1", rank_count=args.ranks,
                rank_affinity=[affinity[i] for i in range(args.ranks)],
                payload_bytes_per_rank=payload, rows=args.rows, layers=args.layers, runs=args.runs,
                dtype="bfloat16", memory="ordinary pageable CPU tensors",
                sequence=sequence, warmup_per_width=args.warmup, bytewise_verified=True, reports=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=28_000)
    parser.add_argument("--layers", type=int, default=60)
    parser.add_argument("--runs", type=int, default=16)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=2, help="alternate ABBA and BAAB blocks")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=90, help="barrier timeout in seconds")
    parser.add_argument("--total-timeout", type=float, default=900)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
