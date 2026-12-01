"""Use identical GLM SM80 kernels for the independent, co-deployed greedy reference."""

import multiprocessing
import sys

if __name__ in ("__main__", "__mp_main__"):
    from runtime.compat.glm51_sm80 import install

    install()
if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args

    launch_server(prepare_server_args(sys.argv[1:]))
