"""Opt-in opaque Torch boundary for the pinned native-plan gather experiment.

The mutable schema matches native gather. No resolver, LRU, or allocator changes.
Registration and binary loading precede Graph capture. This module is deliberately
separate from the independent ctypes microbenchmark.
"""
import hashlib
import os
from pathlib import Path

import torch

from benchmarks.vllm_page_gather import launch, preload

_path = Path(os.environ["HISPARSE_PAGE_GATHER_LIBRARY"])
_expected = os.environ["HISPARSE_PAGE_GATHER_SHA256"]
if len(_expected) != 64 or hashlib.sha256(_path.read_bytes()).hexdigest() != _expected:
    raise RuntimeError("row-parallel gather binary does not match the frozen run")
preload()

_lib = torch.library.Library("hisparse_bench", "FRAGMENT")
_lib.define("page_gather(Tensor host, Tensor(a!) hot, Tensor source, "
            "Tensor destination, Tensor counts, int logical_block_size) -> ()")


def _cuda(host, hot, source, destination, counts, logical_block_size):
    launch(None, host, hot, source, destination, counts, logical_block_size)


def _fake(host, hot, source, destination, counts, logical_block_size):
    return None


_lib.impl("page_gather", _cuda, "CUDA")
torch.library.register_fake("hisparse_bench::page_gather", _fake)


def gather(ops, host, hot, source, destination, counts, logical_block_size):
    """Same signature as the independent native/candidate correctness gate."""
    torch.ops.hisparse_bench.page_gather(
        host, hot, source, destination, counts, logical_block_size)
