"""Private startup hook for the MiniMax layer-boundary profiling twin."""

from hashlib import sha256
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys

from benchmarks import minimax_layer_markers as markers
from benchmarks.pd_nsight_window import bounds


ENV = "MM_LAYER_PROFILE_CONFIG"
RANGE = "HISPARSE_PD_NSYS_RANGE"
MODEL = "sglang.srt.models.minimax_m3"
CONFLICTS = ("MM_TP4_TEACHER_CONFIG", "MM_TEACHER_CONFIG",
             "MM_SGL_MISS_AUDIT", "MM_SGL_NATIVE_SELECTION")


def validate_environment(env, expected_range=None):
    span = env.get(RANGE)
    if not span or expected_range is not None and span != expected_range:
        raise ValueError("layer profiling requires the frozen Nsight ordinal range")
    bounds(span)
    conflicts = [name for name in CONFLICTS if env.get(name) not in (None, "", "0")]
    if conflicts:
        raise ValueError(f"layer profiling conflicts with {', '.join(conflicts)}")
    return span


def load_config(path, env):
    cfg = json.loads(Path(path).read_bytes())
    validate_environment(env, cfg["range"])
    if (type(cfg["tp"]) is not int or cfg["tp"] not in (4, 8)
            or env.get("MM_STEADY_TP") != str(cfg["tp"])):
        raise ValueError("marker profile requires an explicit MiniMax steady TP4 or TP8 worker")
    if any(not re.fullmatch(r"[0-9a-f]{64}", cfg[name])
           for name in ("source_sha256", "binary_sha256")):
        raise ValueError("missing marker binary or model source pin")
    return cfg


def _capture_receipt(cfg, pid, dist):
    if not dist.is_initialized() or dist.get_world_size() != cfg["tp"]:
        raise ValueError("marker capture did not use the declared MiniMax TP world")
    rank = dist.get_rank()
    if type(rank) is not int or not 0 <= rank < cfg["tp"]:
        raise ValueError("invalid marker worker rank")
    row = {name: cfg[name] for name in ("tp", "source_sha256", "binary_sha256", "range")}
    row.update(schema="minimax-layer-marker-startup-v1", rank=rank, pid=pid,
               model_module=MODEL, stage="decoder_graph_capture")
    with (Path(cfg["out"]) / f"startup-rank-{rank}.json").open("x", encoding="utf-8") as handle:
        json.dump(row, handle)


class MarkerFinder(importlib.abc.MetaPathFinder):
    def __init__(self, callback):
        self.callback = callback

    def find_spec(self, fullname, path=None, target=None):
        if fullname != MODEL:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot locate the pinned MiniMax marker target")
        spec.loader = MarkerLoader(spec.loader, self.callback)
        return spec


class MarkerLoader(importlib.abc.Loader):
    def __init__(self, loader, callback):
        self.loader, self.callback = loader, callback

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        self.callback(module)


def enable():
    cfg = load_config(os.environ[ENV], os.environ)
    if MODEL in sys.modules or any(isinstance(finder, MarkerFinder) for finder in sys.meta_path):
        raise ValueError("MiniMax marker import hook installed too late or twice")

    def attach(module):
        def on_capture():
            import torch.distributed as dist

            _capture_receipt(cfg, os.getpid(), dist)

        markers.install(module, library=cfg["library"], binary_sha256=cfg["binary_sha256"],
                        source_sha256=cfg["source_sha256"], on_capture=on_capture)

    sys.meta_path.insert(0, MarkerFinder(attach))


def binary_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()
