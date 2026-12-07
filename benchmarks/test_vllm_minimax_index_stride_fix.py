import hashlib
import os
from pathlib import Path

import pytest

from benchmarks import vllm_minimax_index_stride_fix as fix


def test_rejects_wrong_source_even_with_caller_supplied_matching_hash():
    raw = b"different CUDA source\n"
    with pytest.raises(ValueError, match="unsupported MiniMax writer SHA-256"):
        fix.patch_source(raw, hashlib.sha256(raw).hexdigest())


def test_pinned_m3_writer_patch_changes_only_private_launch_addressing():
    fixture = Path(os.environ.get("VLLM_MINIMAX_CUDA_SOURCE_FIXTURE", str(
        Path(__file__).resolve().parents[1] / "inspection/vllm-indexer-20261130/csrc/libtorch_stable"
        / "fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu"
    )))
    if not fixture.is_file():
        pytest.skip("pinned external CUDA source fixture is unavailable")
    original = fixture.read_text(encoding="utf-8").encode()
    patched = fix.patch_source(original)
    assert hashlib.sha256(patched).hexdigest() == "cd2b9d9985ac17a062b24ade10b2542b5f156dd783dfeefe39e8806ce22b806d"
    assert b"index_cache + sm * kHeadDim" not in patched
    assert patched.count(b"index_cache + idx_offset") == 2
    assert patched.count(b"kv_s_head, kv_s_token, kv_s_dim, idx_block_size, idx_s_block, idx_s_token)") == 2
    signature = b"void fused_minimax_m3_qknorm_rope_kv_insert("
    for anchor, end in ((signature, b"double q_fp8_scale) {"),
                        (b"} else if (isK || isV) {\n          // kv_cache logical shape", b"(kv_cache + off, elems);")):
        assert original.split(anchor)[1].split(end)[0] == patched.split(anchor)[1].split(end)[0]
    with pytest.raises(ValueError, match="unsupported MiniMax writer SHA-256"):
        fix.patch_source(patched)
