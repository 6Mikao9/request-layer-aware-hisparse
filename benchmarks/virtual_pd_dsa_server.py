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


DSV4_PINS = {
    "kernels/ops/kvcache/hisparse.py": "f922d4a52f7d24d252d21e4b7f9a70f9264bb751710626c8610eb2fc662f7e99",
    "srt/mem_cache/deepseek_v4_memory_pool.py": "334188ac59d7d95bf3201c52c62defbb6576f71273b85a89a53798b0b979c5fb",
    "srt/managers/hisparse_coordinator.py": "cfe012ce100ee86dcc5080ca5168d51fd4abd83e8c62ee72d3606b5feafc282e",
    "srt/mem_cache/memory_pool_host.py": "9552593790773ab0049a7574a748d36d39d98a0aeec3dc2bb8278eebf47322c4",
}


def verify(root, codec="dsa"):
    for path, expected in (PINS | (DSV4_PINS if codec == 'dsv4' else {})).items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unsupported SGLang source {path}")


def install(role):
    import sglang
    from runtime.virtual_pd_dsa_worker import install_decode, install_prefill
    codec = os.environ.get("VIRTUAL_PD_CODEC", "dsa")
    verify(Path(sglang.__file__).resolve().parent, codec)
    if codec=="dsa" and os.environ.get("GLM51_SM80_KERNELS"):
        from runtime.compat.glm51_sm80 import install as install_sm80
        install_sm80()
    options = {}
    if codec == "dsv4":
        from runtime.virtual_pd_dsv4 import transfer_rank
        options["codec"] = transfer_rank
        if role == "decode" and os.environ.get("VIRTUAL_PD_C4_MISSES"):
            from runtime.dsv4_pd_misses import install as install_misses
            install_misses(os.environ["VIRTUAL_PD_C4_MISSES"])
    module = importlib.import_module("sglang.srt.disaggregation." + role)
    (install_decode if role == "decode" else install_prefill)(module, **options)
    if role=="decode" and codec=="dsa" and os.environ.get("GLM51_PD_WAVE"):
        from runtime.virtual_pd_glm51_wave import install
        install(module,Path(sglang.__file__).resolve().parent)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codec", choices=("dsa", "dsv4"), default="dsa")
    p.add_argument("--c4-misses", type=Path, help="DSV4 diagnostic only: synchronize and record actual selected/miss counts")
    p.add_argument("--overlap", action="store_true", help="use native scheduler overlap on the PD worker")
    p.add_argument("--role", choices=("prefill", "decode"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--resident-decode", action="store_true", help="restore ordinary device MLA history on D")
    p.add_argument("--hisparse-elastic-config", type=Path)
    p.add_argument("--preflight-source", type=Path, help="check pinned source and launch plan on CPU, then exit")
    p.add_argument("server_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.c4_misses and (args.codec != "dsv4" or args.role != "decode" or args.resident_decode):
        p.error("--c4-misses requires the HiSparse DSV4 decoder")
    if args.resident_decode and (args.role != "decode" or args.hisparse_elastic_config):
        p.error("--resident-decode selects the resident D baseline only")
    if args.role == "prefill" and args.hisparse_elastic_config:
        p.error("producer requires resident full-history DSA")
    server = args.server_args[1:] if args.server_args[:1] == ["--"] else args.server_args
    owned = {"--disaggregation-mode", "--disaggregation-transfer-backend", "--enable-hisparse"}
    if any(arg.split("=")[0] in owned for arg in server):
        p.error("role selects disaggregation mode, transfer backend and HiSparse")
    if args.overlap and "--disable-overlap-schedule" in server:
        p.error('overlap request conflicts with disabled overlap in worker arguments')
    server += ["--disaggregation-mode", args.role, "--disaggregation-transfer-backend", "fake"]
    for flag in ("--disable-radix-cache", "--skip-server-warmup"):
        if flag not in server:
            server.append(flag)
    launch_args = []
    if args.role == "decode":
        from runtime import launch
        if not args.resident_decode:
            server.append("--enable-hisparse")
        if args.hisparse_elastic_config:
            launch_args = ["--hisparse-elastic-config", str(args.hisparse_elastic_config)]
            flags = [] if args.overlap else ["--disable-overlap-schedule"]
            if not any(arg.split('=')[0] == '--cuda-graph-config' for arg in server):
                flags.append('--disable-prefill-cuda-graph')
            elif '--disable-prefill-cuda-graph' in server or '--disable-cuda-graph' in server:
                p.error('select either --cuda-graph-config or legacy graph flags')
            for flag in flags:
                if flag not in server:
                    server.append(flag)
    if args.preflight_source:
        verify(args.preflight_source, args.codec)
        if args.role == "decode":
            if args.hisparse_elastic_config:
                from runtime.elastic_device import verify_digests
                failures = {k: v for k, v in verify_digests(args.preflight_source).items() if v != "ok"}
                if failures:
                    raise ValueError(f"elastic pins differ: {failures}")
            if not args.resident_decode:
                return launch.main([*launch_args, "--dry-run", "--", *server])
        return 0
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ["VIRTUAL_PD_C4_MISSES"] = str(args.c4_misses.resolve()) if args.c4_misses else ""
    os.environ.update(VIRTUAL_PD_CODEC=args.codec, GLM_DSA_HANDOFF_ROLE=args.role, GLM_DSA_HANDOFF_ROOT=str(args.root.resolve()),
                      GLM_DSA_HANDOFF_REVISION=args.revision)
    multiprocessing.set_start_method("spawn")
    install(args.role)
    if args.role == "decode" and not args.resident_decode:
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
