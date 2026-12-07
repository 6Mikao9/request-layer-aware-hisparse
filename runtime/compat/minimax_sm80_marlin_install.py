"""Explicit startup integration for the pinned MiniMax projection experiment."""
import os
from pathlib import Path


def install(extension):
    from . import minimax_sm80 as adapter
    from .minimax_sm80_marlin import load_c_ops, projection_class

    path = str(Path(extension).resolve(strict=True))
    config = adapter.MiniMaxM3Nvfp4Config
    if getattr(config, "_ekv_sm80_patch", False):
        if getattr(config, "_hisparse_sm80_marlin_extension", None) == path:
            return
        raise RuntimeError("Cannot switch an installed SM80 projection backend")

    bf16_env = "EKV_MINIMAX_SM80_BF16"
    marlin_env = "HISPARSE_MINIMAX_SM80_MARLIN"
    old_environment = {key: os.environ.get(key) for key in (bf16_env, marlin_env)}
    original = adapter.Sm80Projection
    try:
        os.environ[marlin_env] = "1"
        projection = projection_class(**load_c_ops(path))
        adapter.Sm80Projection = projection
        os.environ[bf16_env] = "1"
        adapter.install()
        config._hisparse_sm80_marlin_extension = path
    except BaseException:
        adapter.Sm80Projection = original
        raise
    finally:
        for key, value in old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
