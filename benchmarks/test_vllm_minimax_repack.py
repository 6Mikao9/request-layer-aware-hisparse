import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from benchmarks.vllm_test_geometry_fixtures import minimax_config

from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_hma_ssd import Identity, capture
from benchmarks.vllm_minimax_repack import MINIMAX, repack_request, write, read


def snapshot(root):
    model = root / "model"
    model.mkdir()
    write(
        model / "config.json",
        minimax_config(),
    )
    ids = [2, 3]
    key = ids_hash(ids)
    ident = Identity("1" * 64, "2" * 64, "3" * 64, key, 2, 9, 4)
    write(root / "ids.json", ids)
    write(
        root / "job.json",
        dict(
            tp=4,
            model=str(model),
            input_ids_sha256=key,
            prompt_tokens=2,
            checkpoint_sha256="1" * 64,
            tokenizer_sha256="2" * 64,
        ),
    )
    write(
        root / "complete.json",
        dict(tp=4, rank_regions=120, first_token=9, input_sha256=key),
    )
    write(
        root / "ref.json",
        dict(
            input_ids_sha256=key,
            producer_tokens=[9, 8],
            decode_tokens=[8, 7],
            tokens=[9, 8, 7],
            boundary_token=9,
        ),
    )
    for r in range(4):
        rows = {
            (kind, layer): (
                np.full(
                    (2, 512 if kind == "main" else 256),
                    layer + (r if kind == "main" else 0),
                    np.uint8,
                ),
                [0, 1],
            )
            for kind, layer in MINIMAX.keys()
        }
        capture(root, ident, r, rows)
    return dict(
        capture=str(root),
        reference=str(root / "ref.json"),
        input_ids=str(root / "ids.json"),
    )


def test_four_heads_and_replicated_index(tmp_path):
    e = snapshot(tmp_path)
    out = tmp_path / "candidate"
    out.mkdir()
    key = repack_request(e, out)
    for r in range(8):
        dest = out / key / f"rank-{r}"
        assert (dest / "main-59").read_bytes() == bytes([59 + r // 2]) * 1024
        assert (dest / "index-17").read_bytes() == bytes([17]) * 512
        assert read(dest / "receipt.json")["identity"]["tp"] == 8


def test_disagreeing_replicated_index_even_if_correct_digest(tmp_path):
    from hashlib import sha256

    e = snapshot(tmp_path)
    rank = tmp_path / "rank-2"
    payload = bytes([7]) * 512
    (rank / "index-0").write_bytes(payload)
    receipt = read(rank / "receipt.json")
    receipt["regions"]["index-0"][1] = sha256(payload).hexdigest()
    (rank / "receipt.json").write_text(json.dumps(receipt))
    out = tmp_path / "bad"
    out.mkdir()
    with pytest.raises(ValueError, match="replicated index"):
        repack_request(e, out)


def test_linked_capture_checks_source_bytes_and_preserves_rank_mapping(tmp_path):
    e = snapshot(tmp_path)
    out = tmp_path / "linked"
    out.mkdir()
    key = repack_request(e, out, link_sealed=True)
    assert (out / key / "rank-7/main-59").samefile(tmp_path / "rank-3/main-59")
    assert not (out / key / "rank-5/main-59").samefile(tmp_path / "rank-3/main-59")
    path = tmp_path / "rank-0/main-0"
    path.write_bytes(b"X" * path.stat().st_size)
    bad = tmp_path / "bad-links"
    bad.mkdir()
    with pytest.raises(ValueError, match="invalid geometry or bytes"):
        repack_request(e, bad, link_sealed=True)

@pytest.mark.parametrize("field",["num_hidden_layers","head_dim","num_key_value_heads","hidden_size","num_attention_heads"])
def test_real_wrapper_rejects_damaged_text_geometry(tmp_path,field):
    from benchmarks.vllm_minimax_repack import check_model
    cfg=minimax_config()
    cfg["text_config"][field]+=1
    write(tmp_path/"config.json",cfg)
    with pytest.raises(ValueError,match="dimensions"):
        check_model(tmp_path)


def test_missing_unknown_and_foreign_wrapper_dont_default_to_minimax(tmp_path):
    from benchmarks.vllm_hma_geometry import from_model,geometry
    with pytest.raises(FileNotFoundError):
        from_model(tmp_path)
    for cfg in ({},{"architectures":["Unknown"],"text_config":minimax_config()["text_config"]},
                {"architectures":["MiniMaxM3SparseForConditionalGeneration"]}):
        with pytest.raises(ValueError): geometry(cfg)
    assert geometry(minimax_config())==geometry(minimax_config()["text_config"])==MINIMAX
