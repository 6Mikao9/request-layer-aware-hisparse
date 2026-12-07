import os
import sys

try:
    from benchmarks.minimax_startup_probe import run_base_sitecustomize

    run_base_sitecustomize(__file__)
    if os.environ.get("MM_TP4_TEACHER_CONFIG"):
        from benchmarks.minimax_tp4_teacher_worker import PINS, enable

        if any(name in sys.modules for name in PINS):
            raise RuntimeError("base startup imported the pinned teacher targets before the probe")
        enable()
except Exception as error:
    # Python normally logs and suppresses sitecustomize exceptions. A run
    # missing the normal startup hooks or the teacher must stop here.
    raise SystemExit(f"MiniMax TP4 teacher startup failed: {error}") from error
