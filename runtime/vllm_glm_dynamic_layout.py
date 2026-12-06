"""Per-layer GLM-5.3 HMA layout for dynamic tiers.

The pinned builder packs a whole selector unit into one resident and one hot
group, so its pages can only be released for the four layers together. Dynamic
tiers move single layers, so this repack gives every layer its own resident and
hot group. The block stride becomes one 64-token MLA page (73,728 B) and the
21 index pages are split into groups that fit that stride.
"""
from collections import defaultdict
from dataclasses import replace
import math
import re

from runtime import vllm_glm_dynamic_manifest as dm

SCHEMA = "glm53-dynamic-layout-v1"
NAME = re.compile(r"^(?P<base>(?:.*\.)?layers\.(?P<layer>[0-9]+)\.self_attn\.attn)"
                  r"(?P<suffix>\.(?:hisparse_resident|hisparse_hot))?$")


def _spec(group, name):
    spec = group.kv_cache_spec
    return getattr(spec, "kv_cache_specs", {}).get(name, spec)


def layer_id(name):
    match = NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"dynamic GLM layout requires physical attention names: {name!r}")
    return int(match["layer"])


def _role(group):
    role = getattr(group, "role", None)
    return getattr(role, "value", role)


def _layer_groups(native, suffix):
    """One single-layer group per physical layer, in layer order."""
    found = {}
    for group in native:
        if group.block_pool_id != 0:
            raise ValueError("dynamic GPU groups must share native pool zero")
        for name in group.layer_names:
            match = NAME.fullmatch(name)
            if match is None or match["suffix"] != suffix or int(match["layer"]) in found:
                raise ValueError(f"unsupported GLM dynamic group member {name!r}")
            found[int(match["layer"])] = (name, group)
    if set(found) != set(range(dm.LAYERS)):
        raise ValueError(f"expected all 78 GLM layers in the native {suffix} groups")
    out = []
    for layer in range(dm.LAYERS):
        name, group = found[layer]
        spec = replace(group.kv_cache_spec, page_size=dm.MAIN_PAGE_BYTES)
        if spec.block_size != dm.PAGE_TOKENS:
            raise ValueError("expected 64-token GPU pages")
        out.append(replace(group, layer_names=[name], kv_cache_spec=spec))
    return out


def split_index(names, owners_per_block):
    """Balanced chunks of physical index layers, each within one block stride."""
    count = math.ceil(len(names) / owners_per_block)
    size, extra = divmod(len(names), count)
    chunks, start = [], 0
    for chunk in range(count):
        stop = start + size + (chunk < extra)
        chunks.append(names[start:stop])
        start = stop
    return chunks


def repack_dynamic_config(config, manifest, *, available_memory=None, profiling_blocks=None):
    """Return the replaced KV cache config and an auditable layout receipt."""
    groups = config.kv_cache_groups
    source = [g for g in groups if _role(g) == "hisparse_source"]
    index = [g for g in groups if _role(g) == "hisparse_indexer"]
    resident = [g for g in groups if type(g.kv_cache_spec).__name__ == "HiSparseResidentSpec"]
    hot = [g for g in groups if type(g.kv_cache_spec).__name__ == "HiSparseHotSpec"]
    if (len(source) != 1 or len(index) != 1 or not resident or not hot
            or len(groups) != 2 + len(resident) + len(hot) or source[0].block_pool_id is not None
            or not config.hisparse_host_num_blocks or config.num_blocks_by_pool != [config.num_blocks]):
        raise ValueError("expected the native full-layer GLM HiSparse HMA configuration")
    src = source[0]
    names = sorted(src.layer_names, key=layer_id)
    if [layer_id(n) for n in names] != list(range(dm.LAYERS)) or any(
            _spec(src, n).page_size_bytes != dm.MAIN_PAGE_BYTES for n in names):
        raise ValueError("expected 78 host-backed BF16 MLA layers with 72 KiB pages")
    leaders = tuple(layer_id(n) for n in index[0].layer_names)
    if tuple(sorted(leaders)) != manifest.topology.leaders or any(
            _spec(index[0], n).page_size_bytes != dm.INDEX_PAGE_BYTES for n in index[0].layer_names):
        raise ValueError("native index layers disagree with the manifest owners")
    stride = manifest.data["geometry"]["block_stride_bytes"]
    resident_groups = _layer_groups(resident, ".hisparse_resident")
    hot_groups = _layer_groups(hot, ".hisparse_hot")
    if {g.kv_cache_spec.blocks_per_request for g in hot_groups} != {
            math.ceil(manifest.data["geometry"]["device_buffer_size"] / dm.PAGE_TOKENS)}:
        raise ValueError("native hot regions disagree with the manifest device buffer")
    index_names = sorted(index[0].layer_names, key=layer_id)
    index_groups = []
    for chunk in split_index(index_names, stride // dm.INDEX_PAGE_BYTES):
        spec = replace(index[0].kv_cache_spec,
                       kv_cache_specs={name: _spec(index[0], name) for name in chunk})
        index_groups.append(replace(index[0], layer_names=list(chunk), kv_cache_spec=spec))
    gpu_groups = [*index_groups, *resident_groups, *hot_groups]

    gpu_tensors = [t for t in config.kv_cache_tensors if not t.host_resident]
    host_tensors = [t for t in config.kv_cache_tensors if t.host_resident]
    if (not gpu_tensors or {t.block_pool_id for t in gpu_tensors} != {0}
            or len({(t.size, t.block_stride) for t in gpu_tensors}) != 1
            or any(t.size != config.num_blocks * t.block_stride for t in gpu_tensors)
            or sorted((n for t in host_tensors for n in t.layers), key=layer_id) != names):
        raise ValueError("unexpected backing for the native GLM HMA groups")
    budget = gpu_tensors[0].size if available_memory is None else available_memory
    if type(budget) is not int or budget < 0:
        raise ValueError("expected an explicit nonnegative byte budget")
    if profiling_blocks is not None:
        if type(profiling_blocks) is not int or profiling_blocks != config.num_blocks or available_memory != 0:
            raise ValueError("temporary graph profiling must retain the native block override")
        blocks = profiling_blocks
    else:
        blocks = budget // stride
    if blocks < 1:
        raise ValueError("dynamic GLM layout admits no GPU block")

    by_offset = defaultdict(list)
    used = []
    for group in gpu_groups:
        offset = 0
        for name in group.layer_names:
            by_offset[offset].append(name)
            offset += _spec(group, name).page_size_bytes
        if offset > stride:
            raise ValueError("dynamic GLM group exceeds one block stride")
        used.append(offset)
    tensors = host_tensors + [replace(gpu_tensors[0], layers=layers, offset=offset, layer_stride=0,
                                      block_stride=stride, size=blocks * stride)
                              for offset, layers in sorted(by_offset.items())]
    result = replace(config, num_blocks=blocks, num_blocks_by_pool=[blocks], kv_cache_tensors=tensors,
                     kv_cache_groups=[src, *gpu_groups])
    first_resident = 1 + len(index_groups)
    first_hot = first_resident + dm.LAYERS
    receipt = dict(
        schema=SCHEMA, manifest_digest=manifest.digest, stride_bytes=stride, budget_bytes=budget,
        gpu_blocks=blocks, gpu_backing_bytes=blocks * stride, profiling=profiling_blocks is not None,
        index_groups=[[layer_id(n) for n in g.layer_names] for g in index_groups],
        index_group_ids=list(range(1, first_resident)),
        resident_group_ids=list(range(first_resident, first_hot)),
        hot_group_ids=list(range(first_hot, first_hot + dm.LAYERS)),
        group_used_bytes=used, index_block_bytes_per_token_page=len(index_groups) * stride,
        index_payload_bytes_per_token_page=len(index_names) * dm.INDEX_PAGE_BYTES,
        host_blocks=config.hisparse_host_num_blocks, host_block_stride=config.hisparse_host_block_stride,
        max_attention_row=blocks * dm.PAGE_TOKENS - 1, max_slab_byte=blocks * stride - 1,
        int32_rows=blocks * dm.PAGE_TOKENS - 1 < 2**31, int64_byte_offsets=blocks * stride - 1 >= 2**31,
    )
    return result, receipt


def page_address(receipt, layer, block_id, row):
    """Byte offset of one token row of a layer page inside the shared GPU slab."""
    if not 0 <= layer < dm.LAYERS or not 0 < block_id < receipt["gpu_blocks"] or not 0 <= row < dm.PAGE_TOKENS:
        raise ValueError("page address outside the dynamic GLM slab or the null block")
    return block_id * receipt["stride_bytes"] + row * dm.MAIN_ROW_BYTES


def attention_row(receipt, block_id, row):
    """Flat MLA row index used by the sparse attention kernel for the same page."""
    page_address(receipt, 0, block_id, row)
    return block_id * (receipt["stride_bytes"] // dm.MAIN_ROW_BYTES) + row
