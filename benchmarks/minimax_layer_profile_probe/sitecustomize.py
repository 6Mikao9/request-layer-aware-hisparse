import os

try:
    from benchmarks.minimax_startup_probe import run_base_sitecustomize

    run_base_sitecustomize(__file__)
    if os.environ.get("MM_LAYER_PROFILE_CONFIG"):
        from benchmarks.minimax_layer_profile_worker import enable

        enable()
except Exception as error:
    # A plain exception in sitecustomize is logged and swallowed by Python.
    raise SystemExit(f"MiniMax profiling hook failed: {error}") from error
