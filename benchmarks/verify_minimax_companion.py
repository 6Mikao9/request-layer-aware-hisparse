"""Validate the versioned MiniMax companion mount without model, private data or GPUs."""
import argparse
import hashlib
from pathlib import Path
import tarfile
import tempfile
import sys
import os
from types import SimpleNamespace
from unittest.mock import patch
from benchmarks.virtual_pd_minimax_b8 import REPO, configure, repair_wave
from runtime.launch import resolve


FILES = {
    "native_graph_runner.py": "952069a6a143c4f4c2f9396bf226291bb7de477ddbd5ec5ce5dc0e7eb25a9464",
    "minimax-native-pd-waves-v5.tar.gz": "64d5c56de9a291caf47a4fa7e59b54cf5f9bbea465f57adea9538ad4c00c39c4",
    "tp8_file_consumer_runner/run.py": "907d66e500ac5d773867c05913e896c566661feef08e149c5fd33cb89e86a165",
    "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz": "057a81e69c1fc45f3c040597ee2db224de4053ca80575c493498ca33a623d0f6",
    "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz": "5ee673a7b9759a758570aadc44dca9de98484c62373f21e28d28fc899e44df4c",
    "tp4_prefill_v2d/tp4-prefill-v2d.tar.gz": "48f14fe5bd6e2d4795b68bae08ddf612cd3f74b7d16e8fd130100df523d2114d",
}


def verify(root):
    for name, digest in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"companion digest mismatch: {name}")
    directory = root / "tp4_prefill_v2d"
    with tarfile.open(directory / "tp4-prefill-v2d.tar.gz") as bundle:
        for member in bundle.getmembers():
            if member.isfile() and member.name.endswith(".py"):
                if (directory / member.name).read_bytes() != bundle.extractfile(member).read():
                    raise ValueError(f"producer source mismatch: {member.name}")


def verify_receiver(root):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with tarfile.open(root / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz") as bundle:
            bundle.extractall(work, filter="data")
        repair_wave(work / "import_wave.py")
        sys.path.insert(0, tmp)
        try:
            import run as receiver
            overlay = work / "receiver"
            dest = overlay / "sglang/srt/disaggregation"
            dest.mkdir(parents=True)
            with tarfile.open(root / "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz") as bundle:
                for name in ("decode.py", "file_handoff.py"):
                    (dest / name).write_bytes(bundle.extractfile("overlay/" + name).read())
            receiver.patch_overlay(overlay)
            options = SimpleNamespace(model=work, port=31118, context=33792, mem_fraction=.94, sglang_python=work)
            devices = "7,6,5,4,3,2,1,0"
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices):
                if receiver.base.environment(options, work, overlay, None, work)["CUDA_VISIBLE_DEVICES"] != devices:
                    raise ValueError("stock receiver replaced the device map")
            configure(receiver.base, REPO / "runtime/fixtures/elastic/minimax_m3_steady.json", devices)
            argv = receiver.base.command(options, "import")
            argv[argv.index("--max-running-requests") + 1] = "8"
            plan, upstream, _ = resolve(argv[4:])
            if plan.tp_size != 8 or upstream[upstream.index("--disaggregation-mode")+1] != "decode":
                raise ValueError("wrong TP or PD launch")
        finally:
            sys.path.remove(tmp)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    root = parser.parse_args().release
    verify(root)
    verify_receiver(root)
    print("Verified producer and three receiver archives")
