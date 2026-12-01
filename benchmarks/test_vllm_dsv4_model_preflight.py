import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.vllm_dsv4_model_preflight import LOCK, inventory, make_argv
from benchmarks.vllm_hma_batch_producer import prepare


@pytest.mark.parametrize("tp", (4, 8))
def test_original_model_lock_and_matching_argv(tp):
    lock = json.loads(LOCK.read_bytes())
    assert (
        len(lock["weights"]) == 46
        and sum(x["bytes"] for x in lock["weights"]) == 159617149040
    )
    assert sum(x["bytes"] for x in lock["assets"]) + 159617149040 == 159628890287
    p, d = make_argv(Path("/model"), "v4", 8000, 16, 1024, tp)
    assert p[:-1] == d[:-1]
    assert p[p.index("--tensor-parallel-size") + 1] == str(tp)
    assert json.loads(p[-1]) == {"backend": "FLASHMLA_SPARSE_DSV4"}
    assert json.loads(d[-1])["hisparse_config"] == {
        "device_buffer_size": 1024,
        "host_pool_gib": 16,
    }


def test_inventory_metadata_hash_and_complete_existing_manifest(tmp_path):
    name = "s.safetensors"
    payload = b"123"
    (tmp_path / name).write_bytes(payload)
    index = json.dumps({"weight_map": {"layer": name}}).encode()
    iname = "model.safetensors.index.json"
    (tmp_path / iname).write_bytes(index)
    shards = [
        dict(
            filename=name,
            bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    ]
    lock = dict(
        repository="m",
        revision="r",
        weights=shards,
        assets=[
            dict(
                filename=iname,
                bytes=len(index),
                git_blob_sha1=hashlib.sha1(
                    b"blob " + str(len(index)).encode() + b"\0" + index
                ).hexdigest(),
            )
        ],
    )
    manifest = tmp_path / "attest.json"
    manifest.write_text(
        json.dumps(dict(shards=shards, index_sha256=hashlib.sha256(index).hexdigest()))
    )
    assert inventory(tmp_path, lock, manifest)["weight_hash_manifest_verified"]
    (tmp_path / iname).write_bytes(b"z" * len(index))
    with pytest.raises(ValueError, match="metadata differs"):
        inventory(tmp_path, lock, manifest)


def test_real_single_request_plan(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}")
    workload = tmp_path / "w.jsonl"
    workload.write_text('{"input_ids":[1,2]}\n')
    entries = prepare(tmp_path, workload, tmp_path, workload, 8)
    assert len(entries) == 1


def test_real_original_ratio_list_has_non_backbone_trailer():
    from benchmarks.vllm_dsv4_pd import family

    config = {
        "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0],
        "num_hidden_layers": 43,
    }
    geom = family(config)
    assert (
        geom.layers == 43
        and geom.ratios.count(4) == 21
        and geom.ratios.count(128) == 20
    )
