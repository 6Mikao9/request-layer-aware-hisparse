"""Capture an interior TP decode window with Nsight Systems in a diagnostic process."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil


def bounds(raw):
    first, last = map(int, raw.split(":"))
    if first < 2 or last < first:
        raise ValueError("reserve one decode step before and after the measurement")
    return first, last


class CaptureWindow:
    def __init__(self, rank, first, last, cuda):
        self.rank, self.first, self.last, self.cuda = rank, first, last, cuda
        self.previous = None
        self.batch = None

    @classmethod
    def from_env(cls, rank):
        raw = os.environ.get("HISPARSE_PD_NSYS_RANGE")
        if not raw:
            return None
        import torch
        return cls(rank, *bounds(raw), torch.cuda)

    @contextmanager
    def step(self, ordinal, batch):
        if not self.first - 1 <= ordinal <= self.last + 1:
            yield
            return
        if batch < 1 or (self.batch is not None and self.batch != batch):
            raise ValueError("actual B changed inside the profiling window")
        expected = self.first - 1 if self.previous is None else self.previous + 1
        if ordinal != expected:
            raise ValueError("nonconsecutive pure-decode ordinals in Nsight window")
        self.previous, self.batch = ordinal, batch
        if self.rank == 0 and ordinal == self.first - 1:
            self.cuda.synchronize()
            self.cuda.check_error(self.cuda.cudart().cudaProfilerStart())
        try:
            with self.cuda.nvtx.range(f"hisparse_pd/rank={self.rank}/step={ordinal}/B={batch}"):
                yield
        finally:
            if self.rank == 0 and ordinal == self.last + 1:
                self.cuda.synchronize()
                self.cuda.check_error(self.cuda.cudart().cudaProfilerStop())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--range", dest="span", required=True, help="inclusive 1-based D step range, e.g. 48:55")
    p.add_argument("--output", type=Path, required=True, help="new, private report prefix")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    bounds(a.span)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd or not shutil.which("nsys"):
        p.error("require an Nsight Systems CLI and a profiled decoder command")
    if any(Path(str(a.output) + suffix).exists() for suffix in ("", ".nsys-rep", ".sqlite", ".qdstrm")):
        p.error("select a fresh report prefix")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    os.umask(0o077)
    args = ["nsys", "profile", "--wait=all", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
            "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
            "--output=" + str(a.output), *cmd]
    os.execvpe("nsys", args, dict(os.environ, HISPARSE_PD_NSYS_RANGE=a.span))


if __name__ == "__main__":
    main()
