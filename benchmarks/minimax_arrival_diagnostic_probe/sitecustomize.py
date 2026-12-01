"""Independent startup wrapper used only by the profiled arrival entrypoint."""

import os

try:
    from benchmarks.minimax_startup_probe import run_base_sitecustomize

    run_base_sitecustomize(__file__)
    if os.environ.get("MM_ARRIVAL_CONFIG"):
        if os.environ.get("MM_ARRIVAL_DIAGNOSTIC") != "1":
            raise RuntimeError("diagnostic startup requires an explicit profiled worker")
        from benchmarks.minimax_arrival_diagnostic_worker import install

        install()
except Exception as error:
    raise SystemExit(f"MiniMax arrival diagnostic startup failed: {error}") from error
