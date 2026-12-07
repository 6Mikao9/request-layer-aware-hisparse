import os

try:
    from benchmarks.minimax_startup_probe import run_base_sitecustomize

    run_base_sitecustomize(__file__)
    if os.environ.get("MM_ARRIVAL_CONFIG"):
        from benchmarks.minimax_arrival_worker import install_import_hook

        install_import_hook()
except Exception as error:
    raise SystemExit(f"MiniMax arrival startup failed: {error}") from error
