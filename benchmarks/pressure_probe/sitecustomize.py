"""Enable via PYTHONPATH and HISPARSE_PRESSURE_ENGINE in a private benchmark worker."""
import importlib.abc
import importlib.machinery
import os
import sys

engine = os.environ.get("HISPARSE_PRESSURE_ENGINE")
targets = {"sglang": "sglang.srt.model_executor.model_runner", "vllm": "vllm.v1.worker.gpu_model_runner"}


if engine == "vllm" and os.environ.get("VLLM_USE_V2_MODEL_RUNNER", "").lower() in {"1", "true"}:
    engine = "vllm_v2"
    targets[engine] = "vllm.v1.worker.gpu.model_runner"


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        from pressure_worker import install
        install(module, engine)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == targets.get(engine):
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            spec.loader = Loader(spec.loader)
            return spec


if engine in targets:
    sys.meta_path.insert(0, Finder())
