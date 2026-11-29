"""Spawn-safe GLM DSA file PD launcher for the pinned SGLang worker."""
import argparse
import hashlib
import importlib
import multiprocessing
import os
from pathlib import Path

PINS = {
    "srt/disaggregation/prefill.py": "3687f865ba9a94135c46829e1cca5cce367dcca9316978d76b139c66d75486cf",
    "srt/disaggregation/decode.py": "193d65a0cd524759b4aefd653c70ee1b5c23d5f218a5c80dd167178de686525b",
    "srt/managers/scheduler.py": "fc96ed4b680fdf55621a5397f844cfd4cbd30213f44eec8a888b7cce75cafe60",
    "srt/disaggregation/utils.py": "2354e8b3cb804b45e7ea4a03301e7459a0a8daf7b8bddbf0e48437630291ed03",
}


def verify(root):
    for path, expected in PINS.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unsupported SGLang source {path}")


def install(role):
    import sglang
    from runtime.virtual_pd_dsa_worker import install_decode, install_prefill
    verify(Path(sglang.__file__).resolve().parent)
    module = importlib.import_module("sglang.srt.disaggregation." + role)
    (install_decode if role == "decode" else install_prefill)(module)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", choices=("prefill", "decode"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--hisparse-elastic-config", type=Path)
    p.add_argument("--preflight-source", type=Path, help="check pinned source and launch plan on CPU, then exit")
    p.add_argument("server_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.role == "prefill" and args.hisparse_elastic_config:
        p.error("producer requires resident full-history DSA")
    server = args.server_args[1:] if args.server_args[:1] == ["--"] else args.server_args
    owned = {"--disaggregation-mode", "--disaggregation-transfer-backend", "--enable-hisparse"}
    if any(arg.split("=")[0] in owned for arg in server):
        p.error("role selects disaggregation mode, transfer backend and HiSparse")
    server += ["--disaggregation-mode", args.role, "--disaggregation-transfer-backend", "fake"]
    for flag in ("--disable-radix-cache", "--skip-server-warmup"):
        if flag not in server:
            server.append(flag)
    launch_args = []
    if args.role == "decode":
        from runtime import launch
        server.append("--enable-hisparse")
        if args.hisparse_elastic_config:
            launch_args = ["--hisparse-elastic-config", str(args.hisparse_elastic_config)]
            flags = ["--disable-overlap-schedule"]
            if not any(arg.split('=')[0] == '--cuda-graph-config' for arg in server):
                flags.append('--disable-prefill-cuda-graph')
            elif '--disable-prefill-cuda-graph' in server or '--disable-cuda-graph' in server:
                p.error('select either --cuda-graph-config or legacy graph flags')
            for flag in flags:
                if flag not in server:
                    server.append(flag)
    if args.preflight_source:
        verify(args.preflight_source)
        if args.role == "decode":
            if args.hisparse_elastic_config:
                from runtime.elastic_device import verify_digests
                failures = {k: v for k, v in verify_digests(args.preflight_source).items() if v != "ok"}
                if failures:
                    raise ValueError(f"elastic pins differ: {failures}")
            return launch.main([*launch_args, "--dry-run", "--", *server])
        return 0
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ.update(GLM_DSA_HANDOFF_ROLE=args.role, GLM_DSA_HANDOFF_ROOT=str(args.root.resolve()),
                      GLM_DSA_HANDOFF_REVISION=args.revision)
    multiprocessing.set_start_method("spawn")
    install(args.role)
    if args.role == "decode":
        return launch.main([*launch_args, "--", *server])
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args
    launch_server(prepare_server_args(server))
    return 0


if __name__ == "__mp_main__":
    role = os.environ["GLM_DSA_HANDOFF_ROLE"]
    if role == "decode":
        from runtime.launch import install_spawned_worker
        install_spawned_worker()
    install(role)
elif __name__ == "__main__":
    raise SystemExit(main())
