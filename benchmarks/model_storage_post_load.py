"""Opt-in post-load registered-storage receipt for SGLang workers."""
import functools
import importlib.abc
import json
import os
from pathlib import Path
import sys

from benchmarks.model_storage_audit import _storage_summary


_TARGET = "sglang.srt.model_executor.model_runner"
ENV = "HISPARSE_MODEL_STORAGE_DIR"


def _record(module, runner, directory):
    model = runner.model
    devices = {tensor.device.index for tensor in model.parameters() if tensor.device.type == "cuda"}
    if len(devices) != 1 or None in devices:
        raise RuntimeError("Post-load model storage audit requires one CUDA device per worker")
    device = devices.pop()
    dist = module.torch.distributed
    tp_rank = module.get_parallel().tp_rank
    rank = dist.get_rank() if dist.is_initialized() else tp_rank
    pid = os.getpid()
    row = dict(stage="post_load_model", pid=pid, rank=rank, tp_rank=tp_rank, device=device,
               **_storage_summary(model, device))
    target = Path(directory)
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    path = target / f"post-load-storage-rank-{rank}-pid-{pid}.jsonl"
    with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _bind(module):
    original = module.ModelRunner.load_model
    if getattr(original, "_hisparse_post_load_storage", False):
        return

    @functools.wraps(original)
    def load_model(runner, *args, **kwargs):
        result = original(runner, *args, **kwargs)
        directory = os.environ.get(ENV)
        if directory:
            _record(module, runner, directory)
        return result

    load_model._hisparse_post_load_storage = True
    module.ModelRunner.load_model = load_model


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET:
            return None
        # Preserve other previously installed instrumentation finders.
        following = sys.meta_path[sys.meta_path.index(self) + 1:]
        for finder in following:
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        original = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return original.create_module(spec)

            def exec_module(self, module):
                original.exec_module(module)
                _bind(module)

        spec.loader = Loader()
        return spec


def install_import_hook():
    """Hook only ModelRunner.load_model without importing SGLang or Torch."""
    if not os.environ.get(ENV):
        return
    module = sys.modules.get(_TARGET)
    if module is not None:
        _bind(module)
    elif not any(isinstance(finder, _Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
