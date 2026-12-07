from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.vllm_native_dispatch import NativeDecodeGraph
from benchmarks.vllm_native_nsight import (
    ENV, OLD_ENV, NativeCaptureWindow, configured_span, dispatch_identity, main,
)


class CUDA:
    def __init__(self):
        self.events = []
        self.nvtx = self

    def synchronize(self):
        self.events.append("synchronize")

    def cudart(self):
        return SimpleNamespace(cudaProfilerStart=lambda: "start", cudaProfilerStop=lambda: "stop")

    def check_error(self, api):
        self.events.append(api)

    @contextmanager
    def range(self, label):
        self.events.append(label)
        yield


def test_identity_excludes_startup_and_allows_skewed_partial_batches():
    native = NativeDecodeGraph(3)
    readbacks = {"a": 128, "b": 256, "c": 512}
    assert dispatch_identity(native, {"warmup": 0}, [2], {}) is None
    native.observe({"warmup": 0}, [2], [], {})
    first = {"a": 128, "b": 256}
    assert dispatch_identity(native, first, [1, 1], readbacks) == (1, 2, 1, 1)
    native.observe(first, [1, 1], [4], readbacks)
    assert dispatch_identity(native, {"a": 129, "c": 512}, [1, 1], readbacks) == (2, 2, 1, 2)
    with pytest.raises(ValueError, match="verified boundary"):
        dispatch_identity(native, {"a": 130}, [1], readbacks)
    with pytest.raises(ValueError, match="foreign"):
        dispatch_identity(native, {"warmup": 0}, [1], readbacks)


def test_native_capture_guards_only_rank0_and_rejects_holes():
    cuda = CUDA()
    window = NativeCaptureWindow(0, 3, 4, cuda)
    for identity in ((1, 3, 1, 1), (2, 3, 2, 2), (3, 2, 2, 3), (4, 1, 3, 3), (5, 3, 3, 5)):
        with window.dispatch(*identity):
            pass
    assert cuda.events[:2] == ["synchronize", "start"]
    assert "hisparse_pd_native/rank=0/dispatch=3/B=2/Dmin=2/Dmax=3" in cuda.events
    assert cuda.events[-2:] == ["synchronize", "stop"]
    assert cuda.events.count("synchronize") == 2
    assert window.receipt()["last_guard"] == 5

    peer = CUDA()
    window = NativeCaptureWindow(1, 3, 4, peer)
    with window.dispatch(2, 3, 2, 2):
        pass
    with pytest.raises(ValueError, match="nonconsecutive"):
        with window.dispatch(4, 3, 2, 2):
            pass
    assert all(event.startswith("hisparse_pd_native") for event in peer.events)
    with pytest.raises(ValueError, match="both guarded boundaries"):
        window.receipt()


def test_native_range_is_explicit_and_profiled_only():
    assert configured_span("clean", True, {}) is None
    assert configured_span("profiled", True, {OLD_ENV: "3:4"}) is None
    assert configured_span("profiled", True, {ENV: "96:128"}) == (96, 128)
    for mode, native, env in (
        ("clean", True, {ENV: "96:128"}),
        ("profiled", False, {ENV: "96:128"}),
        ("profiled", True, {ENV: "96:128", OLD_ENV: "33:64"}),
    ):
        with pytest.raises(ValueError, match="profiled native dispatch"):
            configured_span(mode, native, env)
    with pytest.raises(ValueError):
        configured_span("profiled", True, {ENV: "1:128"})


def test_cli_execs_range_api_with_native_env_only(tmp_path, monkeypatch):
    from benchmarks import vllm_native_nsight as module

    seen = []
    monkeypatch.delenv(OLD_ENV, raising=False)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/bin/nsys")
    monkeypatch.setattr(module.os, "umask", lambda mode: None)
    monkeypatch.setattr(module.os, "execvpe", lambda *args: seen.append(args))
    path = tmp_path / "capture"
    monkeypatch.setattr("sys.argv", ["native-nsys", "--range", "96:128",
                                    "--output", str(path), "--", "worker", "profiled"])
    main()
    program, command, env = seen[0]
    assert program == "nsys"
    assert "--capture-range=cudaProfilerApi" in command
    assert command[-2:] == ["worker", "profiled"]
    assert env[ENV] == "96:128" and OLD_ENV not in env
