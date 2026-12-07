"""Capture nonempty native vLLM dispatches under Nsight Systems."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil

from benchmarks.pd_nsight_window import bounds


ENV = "HISPARSE_PD_NATIVE_NSYS_RANGE"
OLD_ENV = "HISPARSE_PD_NSYS_RANGE"


def configured_span(mode, native, env=None):
    env = os.environ if env is None else env
    raw = env.get(ENV)
    if not raw:
        return None
    if mode != "profiled" or not native or env.get(OLD_ENV):
        raise ValueError("native Nsight capture requires profiled native dispatch and no synchronized D range")
    return bounds(raw)


def dispatch_identity(native, computed, counts, readbacks):
    """Get a verified nonempty execution round before the worker submits it."""
    ids = set(computed)
    if not native.rows and ids and not ids.intersection(readbacks):
        return None
    if len(readbacks) != native.batch or not ids or ids - set(readbacks) or counts != [1] * len(ids):
        raise ValueError("native Nsight round contains foreign, unverified or non-unit work")
    ordinals = [int(computed[rid]) - readbacks[rid] + 1 for rid in computed]
    if any(ordinal != native.progress[rid] + 1 or ordinal > 512
           for rid, ordinal in zip(computed, ordinals)):
        raise ValueError("native Nsight round did not advance from the verified boundary")
    return len(native.rows) + 1, len(ids), min(ordinals), max(ordinals)


class NativeCaptureWindow:
    def __init__(self, rank, first, last, cuda):
        self.rank, self.first, self.last = rank, first, last
        self.cuda = cuda
        self.previous = None

    @contextmanager
    def dispatch(self, round_number, batch, min_d, max_d):
        if not self.first - 1 <= round_number <= self.last + 1:
            yield
            return
        expected = self.first - 1 if self.previous is None else self.previous + 1
        if round_number != expected or batch < 1 or not 1 <= min_d <= max_d <= 512:
            raise ValueError("nonconsecutive or invalid native Nsight dispatch")
        self.previous = round_number
        if self.rank == 0 and round_number == self.first - 1:
            self.cuda.synchronize()
            self.cuda.check_error(self.cuda.cudart().cudaProfilerStart())
        try:
            label = (f"hisparse_pd_native/rank={self.rank}/dispatch={round_number}/B={batch}"
                     f"/Dmin={min_d}/Dmax={max_d}")
            with self.cuda.nvtx.range(label):
                yield
        finally:
            if self.rank == 0 and round_number == self.last + 1:
                self.cuda.synchronize()
                self.cuda.check_error(self.cuda.cudart().cudaProfilerStop())

    def receipt(self):
        if self.previous != self.last + 1:
            raise ValueError("native Nsight capture did not reach both guarded boundaries")
        return dict(first=self.first, last=self.last, first_guard=self.first - 1,
                    last_guard=self.last + 1, scope="verified_nonempty_worker_dispatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range", dest="span", required=True, help="inclusive native worker dispatch rounds")
    parser.add_argument("--output", type=Path, required=True, help="fresh private report prefix")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        bounds(args.span)
    except ValueError as error:
        parser.error(str(error))
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not shutil.which("nsys"):
        parser.error("require an Nsight Systems CLI and a profiled decoder command")
    if os.environ.get(OLD_ENV):
        parser.error("unset the synchronized D Nsight range before native dispatch capture")
    if any(Path(str(args.output) + suffix).exists() for suffix in ("", ".nsys-rep", ".sqlite", ".qdstrm")):
        parser.error("select a fresh report prefix")
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.umask(0o077)
    cmd = ["nsys", "profile", "--wait=all", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
           "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
           "--output=" + str(args.output), *command]
    os.execvpe("nsys", cmd, dict(os.environ, **{ENV: args.span}))


if __name__ == "__main__":
    main()
