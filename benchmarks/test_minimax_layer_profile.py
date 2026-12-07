import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks import minimax_layer_profile as profile
from benchmarks import minimax_layer_profile_worker as worker


def test_finder_targets_exact_module_after_source_execution(tmp_path, monkeypatch):
    events = []
    source = tmp_path / "minimax_m3.py"
    source.write_text("loaded = True\n", encoding="utf-8")
    finder = worker.MarkerFinder(lambda module: events.append(module.loaded))
    original = importlib.util.spec_from_file_location(worker.MODEL, source)
    monkeypatch.setattr(worker.importlib.machinery.PathFinder, "find_spec", lambda *_: original)
    assert finder.find_spec("sglang.srt.models.minimax_m3_extra") is None
    spec = finder.find_spec(worker.MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert events == [True]


@pytest.mark.parametrize("env", [
    {},
    {worker.RANGE: "1:5"},
    {worker.RANGE: "3:5", "MM_TP4_TEACHER_CONFIG": "/tmp/teacher.json"},
    {worker.RANGE: "3:5", "MM_TEACHER_CONFIG": "/tmp/teacher.json"},
    {worker.RANGE: "3:5", "MM_SGL_MISS_AUDIT": "1"},
    {worker.RANGE: "3:5", "MM_SGL_NATIVE_SELECTION": "1"},
])
def test_rejects_missing_profile_window_and_conflicting_probes(env):
    with pytest.raises(ValueError):
        worker.validate_environment(env)


def test_wrapper_attaches_only_to_worker_and_relabels_terminal_receipt(tmp_path):
    out = tmp_path / "result"
    out.mkdir()
    env = {worker.RANGE: "3:5", "MM_STEADY_TP": "4", "PYTHONPATH": "frozen-kit"}

    def service(cmd, child_env, destination, port):
        assert child_env is not env
        assert Path(child_env["PYTHONPATH"].split(profile.os.pathsep)[0]).name == "minimax_layer_profile_probe"
        cfg = worker.load_config(child_env[worker.ENV], child_env)
        for rank in range(4):
            dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 4,
                                   get_rank=lambda rank=rank: rank)
            worker._capture_receipt(cfg, rank + 15, dist)

    def save(path, obj):
        path.write_text(json.dumps(obj), encoding="utf-8")

    def original(a, runner):
        runner.base.service([], env, out / "worker", 0)
        runner.base.save(out / "complete.json", {"client_outputs_verified": True})

    steady = SimpleNamespace(run=original, tensor_parallel_size=lambda a: 4)
    runner = SimpleNamespace(base=SimpleNamespace(service=service, save=save))
    run = profile.instrument(steady, library=tmp_path / "test.so", binary_sha256="a" * 64,
                             source_sha256="b" * 64, span="3:5")
    for arm in ("ref", "C"):
        with pytest.raises(ValueError, match="steady decoder"):
            run(SimpleNamespace(arm=arm, execute=True, out=out), runner)
    run(SimpleNamespace(arm="D", execute=True, out=out), runner)
    root = out / "layer-profile"
    summary = json.loads((root / "profile-complete.json").read_bytes())
    assert summary["client_outputs_verified"]
    assert not summary["timing_qualified"]
    assert [row["rank"] for row in summary["marker_startup_receipts"]] == list(range(4))
    assert not (out / "complete.json").exists()
    assert worker.ENV not in env
    assert runner.base.service is service and runner.base.save is save
    (root / "startup-rank-1.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        profile.startup_receipts(root, json.loads((root / "config.json").read_bytes()))


def test_startup_receipt_rejects_wrong_world(tmp_path):
    dist = SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 8)
    with pytest.raises(ValueError, match="declared MiniMax TP world"):
        worker._capture_receipt({"tp": 4}, 11, dist)


def test_python_startup_runs_existing_hook_before_marker_enable(tmp_path):
    original = tmp_path / "base"
    original.mkdir()
    (original / "sitecustomize.py").write_text(
        "import os, sys, types\n"
        "from pathlib import Path\n"
        "path = Path(os.environ['PROBE_STARTUP_TEST_LOG'])\n"
        "path.write_text('base', encoding='utf-8')\n"
        "def enable():\n"
        "    assert path.read_text(encoding='utf-8') == 'base'\n"
        "    path.write_text('base,marker', encoding='utf-8')\n"
        "sys.modules['benchmarks.minimax_layer_profile_worker'] = "
        "types.SimpleNamespace(enable=enable)\n",
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]
    probe = repo / "benchmarks/minimax_layer_profile_probe"
    destination = tmp_path / "startup.txt"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (probe, original, repo))),
               MM_LAYER_PROFILE_CONFIG="synthetic", PROBE_STARTUP_TEST_LOG=str(destination))
    result = subprocess.run([sys.executable, "-c", "print('startup complete')"], cwd=tmp_path,
                            env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "startup complete"
    assert destination.read_text(encoding="utf-8") == "base,marker"
