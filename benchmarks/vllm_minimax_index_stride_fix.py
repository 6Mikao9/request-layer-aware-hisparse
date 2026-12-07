"""Generate a stride-aware copy of the pinned MiniMax CUDA index writer."""

import argparse
from hashlib import sha256
from pathlib import Path


SOURCE_SHA256 = "0ba581500c30844b55de482386715ec5e1bbe9dcb09c174b221d50fa205f6b86"


def patch_source(raw, expected_sha256=SOURCE_SHA256):
    actual = sha256(raw).hexdigest()
    if actual != expected_sha256 or expected_sha256 != SOURCE_SHA256:
        raise ValueError(f"unsupported MiniMax writer SHA-256: actual {actual}, required {SOURCE_SHA256}")
    source = raw.decode("utf-8")

    def replace(old, new, count=1):
        nonlocal source
        if source.count(old) != count:
            raise ValueError(f"unexpected CUDA patch anchor count for {old!r}")
        source = source.replace(old, new)

    replace("#include <cmath>\n", "#include <cmath>\n#include <cstdint>\n")
    replace("// [nb*bs, 128]; scalar_t or e4m3 byte", "// [nb,bs,128]; scalar_t or e4m3 byte")
    replace("    int64_t const kv_s_dim) {", "    int64_t const kv_s_dim, int64_t const idx_block_size,\n"
            "    int64_t const idx_s_block, int64_t const idx_s_token) {")
    replace("        if (isIK) {\n          if constexpr (kFp8Idx) {",
            "        if (isIK) {\n"
            "          // Slot IDs encode logical pages, including for gapped HMA views.\n"
            "          int64_t const idx_block = sm / idx_block_size;\n"
            "          int64_t const idx_token = sm % idx_block_size;\n"
            "          int64_t const idx_offset =\n"
            "              idx_block * idx_s_block + idx_token * idx_s_token + dim_base;\n"
            "          if constexpr (kFp8Idx) {")
    replace("index_cache + sm * kHeadDim + dim_base", "index_cache + idx_offset", count=2)
    replace("    int64_t const kv_s_dim, bool const has_index, bool const insert_kv,",
            "    int64_t const kv_s_dim, int64_t const idx_block_size,\n"
            "    int64_t const idx_s_block, int64_t const idx_s_token,\n"
            "    bool const has_index, bool const insert_kv,")
    replace("        kv_s_head, kv_s_token, kv_s_dim)",
            "        kv_s_head, kv_s_token, kv_s_dim, idx_block_size, idx_s_block, idx_s_token)", count=2)
    replace("      kv_s_dim, has_index, insert_kv, process_index, fp8_idx, stream)",
            "      kv_s_dim, idx_block_size, idx_s_block, idx_s_token,                       \\\n"
            "      has_index, insert_kv, process_index, fp8_idx, stream)")
    replace("  torch::stable::Tensor const* effective_index_slot_mapping = nullptr;",
            "  int64_t idx_block_size = 0, idx_s_block = 0, idx_s_token = 0;\n"
            "  torch::stable::Tensor const* effective_index_slot_mapping = nullptr;")
    replace('          "insert mode requires index_cache matching qkv dtype or fp8 e4m3");',
            '          "insert mode requires index_cache matching qkv dtype or fp8 e4m3");\n'
            '      STD_TORCH_CHECK(\n'
            '          index_cache->is_cuda() &&\n'
            '              index_cache->get_device_index() == qkv.get_device_index() &&\n'
            '              index_cache->dim() == 3 && index_cache->size(0) > 0 &&\n'
            '              index_cache->size(1) > 0 && index_cache->size(2) == kHeadDim &&\n'
            '              index_cache->stride(2) == 1,\n'
            '          "index_cache must be [nb,bs,128] on the qkv device with contiguous channels");\n'
            '      idx_block_size = index_cache->size(1);\n'
            '      idx_s_block = index_cache->stride(0);\n'
            '      idx_s_token = index_cache->stride(1);\n'
            '      constexpr int64_t vector_elems = vllm::minimax_m3_fused_ops::kElemsPerLane;\n'
            '      int64_t const vector_bytes = vector_elems *\n'
            '          (index_cache->scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn ? 1 : 2);\n'
            '      STD_TORCH_CHECK(\n'
            '          idx_s_token >= kHeadDim && idx_s_token % vector_elems == 0 &&\n'
            '              idx_s_block >= kHeadDim && idx_s_block % vector_elems == 0 &&\n'
            '              idx_block_size - 1 <= (idx_s_block - kHeadDim) / idx_s_token &&\n'
            '              reinterpret_cast<std::uintptr_t>(index_cache->data_ptr()) % vector_bytes == 0,\n'
            '          "index_cache pages and rows must be nonoverlapping and vector aligned");')
    return source.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--sha256", default=SOURCE_SHA256)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("destination must be a new file")
    updated = patch_source(args.source.read_bytes(), args.sha256)
    with args.destination.open("xb") as stream:
        stream.write(updated)
    print(sha256(updated).hexdigest())


if __name__ == "__main__":
    main()
