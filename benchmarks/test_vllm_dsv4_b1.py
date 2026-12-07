import pytest
from benchmarks.vllm_dsv4_b1 import certify, sample, obj_hash, sha, token_hash, SOURCE, REV
import json
import os
from unittest.mock import patch

from benchmarks.vllm_dsv4_b1 import bind_tp4_devices, wait_idle_tp4


def test_fixed_pack(tmp_path):
    ids = [11, 22, 33]
    key = token_hash(ids)
    for name in ("config.json", "tokenizer.json", "boundaries.jsonl"):
        (tmp_path / name).write_text("{}")
    req = dict(input_sha256=key, input_ids=ids, input_tokens=3, split="validation", max_new_tokens=512)
    (tmp_path / "requests.jsonl").write_text(json.dumps(req))
    pins = {f: sha(tmp_path / f) for f in ("config.json", "tokenizer.json")}
    mf = dict(source=SOURCE, revision=REV, family="dsv4", model_revision="target",
              generation_prompt=True, truncation=False, reserve_output_tokens=513, tokenizer_files=pins,
              tokenizer_sha256=obj_hash(pins), workload_sha256=sha(tmp_path / "requests.jsonl"),
              boundaries_sha256=sha(tmp_path / "boundaries.jsonl"))
    (tmp_path / "manifest.json").write_text(json.dumps(mf))
    assert sample(tmp_path, tmp_path, "target", key) == req
    with pytest.raises(ValueError, match="absent"):
        sample(tmp_path, tmp_path, "target", "0"*64)
    (tmp_path / "tokenizer.json").write_text("changed")
    with pytest.raises(ValueError, match="tokenizer"):
        sample(tmp_path, tmp_path, "target", key)


def test_require_every_step_and_host_readback():
    r = dict(mode="qualify",cache_mode="hybrid",requests=1,rank_imports=8,
             max_tokens=512,ignore_eos=True,full_batch_graph_steps_per_rank=512,
             pure_decode_steps_per_rank=[512]*8,steady_graph_steps_after_32_per_rank=[480]*8,
             completions=[dict(decode_tokens=[1]*512,finish="length")],host_only_layer_rows_per_rank=[2]*8)
    certify(r, "hybrid")
    certify(dict(r,full_batch_graph_steps_per_rank=511), "hybrid")
    for k,v in (("full_batch_graph_steps_per_rank",479), ("rank_imports",7),
                ("pure_decode_steps_per_rank",[512]*7+[511]),
                ("steady_graph_steps_after_32_per_rank",[480]*7+[479]),
                ("host_only_layer_rows_per_rank",[2]*7+[0])):
        with pytest.raises(ValueError):
            certify(dict(r, **{k:v}), "hybrid")


def test_tp4_qualification_and_gpu_binding(monkeypatch):
    result = dict(mode="qualify", cache_mode="resident", requests=1, tp=4,
                  rank_imports=4, max_tokens=512, ignore_eos=True,
                  full_batch_graph_steps_per_rank=511, pure_decode_steps_per_rank=[512]*4,
                  steady_graph_steps_after_32_per_rank=[480]*4,
                  completions=[dict(decode_tokens=[1]*512, finish="length")])
    certify(result, "resident", 4)
    with pytest.raises(ValueError):
        certify(dict(result, rank_imports=3), "resident", 4)
    with pytest.raises(ValueError):
        certify(result, "resident")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unchanged")
    listing = "\n".join(f"GPU-{i}" for i in range(8))
    allowed = ["GPU-6", "GPU-5", "GPU-7", "GPU-4"]
    with patch("benchmarks.vllm_dsv4_b1.subprocess.check_output", return_value=listing):
        bind_tp4_devices(allowed)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ",".join(allowed)
    with patch("benchmarks.vllm_dsv4_b1.subprocess.check_output", return_value="GPU-1\n"):
        wait_idle_tp4(0, uuids=allowed)
    with patch("benchmarks.vllm_dsv4_b1.subprocess.check_output", return_value="GPU-6\n"):
        with pytest.raises(RuntimeError, match="active"):
            wait_idle_tp4(0, uuids=allowed)
    with patch("benchmarks.vllm_dsv4_b1.subprocess.check_output", return_value=listing):
        with pytest.raises(ValueError, match="not visible"):
            bind_tp4_devices(allowed[:3] + ["GPU-9"])
        with pytest.raises(ValueError, match="distinct"):
            bind_tp4_devices(allowed[:3] + allowed[:1])


def test_service_waits_only_on_the_supplied_teardown_scope(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from benchmarks import vllm_hma_roundtrip as roundtrip

    idle = Mock()
    process = Mock(pid=1)
    process.poll.return_value = None
    monkeypatch.setattr(roundtrip.os, "killpg", Mock(), raising=False)
    monkeypatch.setattr(roundtrip.signal, "SIGKILL", 9, raising=False)
    with patch.object(roundtrip.subprocess, "Popen", return_value=process), \
            patch.object(roundtrip.socket, "socket"), patch.object(roundtrip, "urlopen") as health:
        health.return_value.__enter__.return_value.status = 200
        with roundtrip.service(["vllm"], "http://127.0.0.1:8000", tmp_path / "log", 1,
                               wait_for_idle=idle):
            idle.assert_not_called()
    idle.assert_called_once_with(120)


def test_tp4_stage_rejects_a_different_uuid_rank_order(tmp_path, monkeypatch):
    import sys
    from benchmarks.vllm_dsv4_b1 import main

    uuids = [f"GPU-{i}" for i in range(4)]
    (tmp_path / "b1.json").write_text(json.dumps(dict(tp=4, gpu_uuids=uuids)))
    monkeypatch.setattr(sys, "argv", ["b1", "p", "--out", str(tmp_path),
                                     "--gpu-uuids", *reversed(uuids)])
    with pytest.raises(ValueError, match="sealed B1 plan"):
        main()
