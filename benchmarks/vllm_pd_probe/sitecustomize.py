"""Install the export hook only for the explicitly selected r29 V2 producer."""
import importlib.abc
import importlib.machinery
import os
import sys


class Hook(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        host = fullname in PINS
        scheduler = fullname == "vllm.v1.core.sched.scheduler" and os.environ.get("VLLM_HMA_SSD_WAVE")
        if not host and not scheduler and fullname != "vllm.v1.worker.gpu.model_runner":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname,path)
        original = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self,spec):
                return original.create_module(spec)

            def exec_module(self,module):
                if host:
                    from pathlib import Path
                    from benchmarks.vllm_minimax_host import patch
                    raw = patch(fullname, Path(spec.origin).read_bytes())
                    exec(compile(raw, spec.origin, "exec"), module.__dict__)
                    return
                if scheduler:
                    from pathlib import Path
                    from benchmarks.vllm_hma_wave_overlay import patch_source
                    raw = patch_source(Path(spec.origin).read_bytes())
                    exec(compile(raw,spec.origin,"exec"),module.__dict__)
                    return
                original.exec_module(module)
                if os.environ.get("VLLM_HMA_SSD_WAVE"):
                    from benchmarks.vllm_hma_wave import bind_worker
                    bind_worker(module)
                elif os.environ.get("VLLM_HMA_SSD_RESTORE"):
                    from benchmarks.vllm_hma_decoder import bind_worker
                    bind_worker(module)
                else:
                    from benchmarks.vllm_hma_producer import install
                    install(module)

        spec.loader = Loader()
        return spec


if any(os.environ.get(k) for k in ("VLLM_HMA_SSD_CAPTURE","VLLM_HMA_SSD_RESTORE","VLLM_HMA_SSD_WAVE")):
    from benchmarks.vllm_minimax_host import PINS
    sys.meta_path.insert(0,Hook())

if os.environ.get("VLLM_DSV4_PD_ABI") in ("c4-v1", "resident-sm80"):
    from benchmarks.vllm_dsv4_abi import install
    install()

if os.environ.get("VLLM_GLM_PD_INDEXER") == "sm80-tail-v1":
    from benchmarks.vllm_glm_indexer_sm80 import Finder
    sys.meta_path.insert(0, Finder())
