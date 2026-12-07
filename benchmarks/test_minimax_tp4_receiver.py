"""CPU coverage for the pinned four-rank overlay."""

from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import runpy
import sys
import tarfile
from types import SimpleNamespace

import pytest

from benchmarks import minimax_tp4_receiver as tp4
from benchmarks import virtual_pd_minimax_b8 as frozen
from runtime import elastic_device


RELEASE = Path(os.environ.get(
    "MINIMAX_PINNED_RELEASE",
    "D:/ws/01_研究/实验环境/sparse-kv-lab/vmm_elastic_pool/e2e/inspection/minimax-a100-night-20261122",
))


@pytest.fixture
def pinned_overlay(tmp_path, monkeypatch):
    graph = RELEASE / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz"
    consumer = RELEASE / "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz"
    if not graph.is_file() or not consumer.is_file():
        pytest.skip("set MINIMAX_PINNED_RELEASE to the pinned graph and consumer bundle directory")
    assert sha256(graph.read_bytes()).hexdigest() == frozen.GRAPH_BUNDLE_SHA
    bundle = tmp_path / "bundle"
    with tarfile.open(graph) as archive:
        archive.extractall(bundle, filter="data")
    frozen.repair_wave(bundle / "import_wave.py")
    monkeypatch.syspath_prepend(str(bundle))
    for name in ("b1_runner", "cohort"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    runner_spec = importlib.util.spec_from_file_location("minimax_tp4_fixture", bundle / "run.py")
    runner = importlib.util.module_from_spec(runner_spec)
    runner_spec.loader.exec_module(runner)
    assert sha256(consumer.read_bytes()).hexdigest() == runner.base.CONSUMER
    overlay = tmp_path / "overlay"
    directory = overlay / "sglang/srt/disaggregation"
    directory.mkdir(parents=True)
    with tarfile.open(consumer) as archive:
        for name in ("decode.py", "file_handoff.py"):
            (directory / name).write_bytes(archive.extractfile("overlay/" + name).read())
    # The frozen patch uses platform text defaults. Match Linux archive bytes
    # when this fixture exercises the overlay builder on Windows.
    write_text = Path.write_text

    def write_lf(path, text, *args, **kwargs):
        kwargs.setdefault("newline", "\n")
        return write_text(path, text, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_lf)
    frozen.enable_overlap(runner)
    yield runner, overlay, directory
    for name in ("b1_runner", "cohort"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("resident", [False, True])
def test_pinned_rank_mapping_and_runtime_digests(pinned_overlay, monkeypatch, resident):
    runner, overlay, directory = pinned_overlay
    if resident:
        frozen.enable_resident(runner)
    runner.patch_overlay(overlay)
    receipt = tp4.apply_overlay(overlay, resident=resident)
    assert receipt["patched_sha256"] == tp4.PATCHED[resident]
    guarded = elastic_device.verify_digests(overlay / "sglang", file_handoff=tp4.VARIANT)
    disaggregation = {Path(path).name: result for path, result in guarded.items()
                      if path.startswith("srt/disaggregation/")}
    if not resident:
        assert disaggregation == {name: "ok" for name in
                                   ("decode.py", "file_handoff.py", "import_wave.py", "import_replay.py")}
    assert 'votes=[None]*4' in (directory / "import_wave.py").read_text()

    # Run the import function through its source-rank lookup on each logical rank.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    if resident:
        monkeypatch.setitem(sys.modules, "benchmarks.minimax_resident", SimpleNamespace(commit=None))
    restore = runpy.run_path(str(directory / "file_handoff.py"))["restore"]
    ids = [100]
    manifest = dict(schema="minimax-tp4-prefill-v1", index_replicas_equal=True,
                    main_source_rank_for_tp8=[i//2 for i in range(8)], prompt_tokens=1,
                    input_sha256=restore.__globals__["ids_hash"](ids),
                    files={f"rank-{rank}/mapping.json": "hash" for rank in range(4)})

    class Rows:
        ndim = 1

        def __len__(self):
            return 1

        def unique(self):
            return self

        def min(self):
            return 1

    class MappingLookup(Exception):
        pass

    for rank in range(4):
        def checked(path, digest):
            assert path == directory / f"rank-{rank}/mapping.json"
            assert digest == "hash"
            raise MappingLookup

        monkeypatch.setitem(restore.__globals__, "checked", checked)
        with pytest.raises(MappingLookup):
            restore(directory, manifest, rank, ids, None, None, Rows(), Rows())
    with pytest.raises(ValueError, match="unsupported producer geometry"):
        restore(directory, manifest, 4, ids, None, None, Rows(), Rows())


def test_drift_rejected_before_either_file_is_written(pinned_overlay):
    runner, overlay, directory = pinned_overlay
    runner.patch_overlay(overlay)
    transport = directory / "file_handoff.py"
    source = transport.read_bytes()
    wave = directory / "import_wave.py"
    wave.write_bytes(wave.read_bytes() + b"# drift\n")
    with pytest.raises(ValueError, match="unrecognized MiniMax receiver source import_wave.py"):
        tp4.apply_overlay(overlay)
    assert transport.read_bytes() == source
