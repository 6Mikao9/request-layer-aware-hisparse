import os
if os.environ.get("MM_TEACHER_CONFIG"):
    from benchmarks.minimax_tp8_teacher_worker import enable
    enable()
