"""GLM-5.3 dynamic KV layout construction (fork step 2b).

Builds the tranche/slab KVCacheConfig described by vllm_glm_dynamic_repack_plan:
one host source for all 78 layers, one native index group, per-owner resident
and hot units, and one aliased GPU pool.
"""
from collections import defaultdict
from dataclasses import replace

LAYERS = 78
OWNERS = (0, 1, 2, *range(6, 78, 4))
PAGE_TOKENS = 64
MAIN_BYTES = PAGE_TOKENS * 1152
INDEX_BYTES = PAGE_TOKENS * 132
MAIN_SUFFIX = ".hisparse_resident"
HOT_SUFFIX = ".hisparse_hot"


def layer_name(layer):
    return f"model.layers.{layer}.self_attn.attn"


def tranche_units(layer_order, group_size=1):
    order = tuple(layer_order)
    if sorted(order) != list(range(LAYERS)):
        raise ValueError("layer_order must be a permutation of 78 layers")
    if type(group_size) is not int or not 1 <= group_size <= 4:
        raise ValueError("group_size must be 1..4")
    return tuple(tuple(order[start:start + group_size]) for start in range(0, LAYERS, group_size))


def _main_specs(torch):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole
    specs = {}
    for layer in range(LAYERS):
        specs[layer_name(layer)] = MLAAttentionSpec(
            PAGE_TOKENS, num_kv_heads=1, head_size=576, dtype=torch.bfloat16,
            cache_role=SparseCacheRole.SPARSE, is_index_group_leader=layer in OWNERS)
    return specs


def _index_specs(torch):
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole
    return {
        layer_name(owner): MLAAttentionSpec(
            PAGE_TOKENS, num_kv_heads=1, head_size=132, dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER)
        for owner in OWNERS
    }


def build_dynamic_config(layer_order, tiers, *, gpu_budget, host_budget, tp=8,
                         blocks_per_request=4096, group_size=1):
    """Return (KVCacheConfig, receipt) for a dynamic GLM gear slab."""
    import torch
    from vllm.v1.kv_cache_interface import (
        HiSparseHotSpec, HiSparseResidentSpec, KVCacheConfig, KVCacheGroupSpec,
        KVCacheGroupRole, KVCacheTensor, UniformTypeKVCacheSpecs,
    )
    order = tuple(layer_order)
    tiers = tuple(tiers)
    if sorted(order) != list(range(LAYERS)):
        raise ValueError("layer_order must be a permutation of 78 layers")
    if not tiers or tiers[0] != 0 or tiers[-1] >= LAYERS:
        raise ValueError("tiers must start at 0 and end below 78")
    if gpu_budget <= 0 or host_budget <= 0 or tp not in (4, 8):
        raise ValueError("invalid budget or TP")
    units = tranche_units(order, group_size)
    if len(units) * group_size < LAYERS:
        raise ValueError("tranches do not cover every layer")
    main = _main_specs(torch)
    index = _index_specs(torch)
    index_page = len(index) * INDEX_BYTES
    resident_page = LAYERS * MAIN_BYTES
    stride = index_page + resident_page + resident_page  # index + resident + hot views
    blocks = gpu_budget // stride
    if blocks < 1:
        raise ValueError("no dynamic GPU block fits the slab")
    host_stride = LAYERS * MAIN_BYTES
    host_blocks = host_budget // host_stride
    if host_blocks < 1:
        raise ValueError("host pool too small for one full page")
    source_spec = UniformTypeKVCacheSpecs(PAGE_TOKENS, dict(main))
    source = KVCacheGroupSpec(list(main), source_spec, block_pool_id=None,
                              enable_kv_transfer=False, role=KVCacheGroupRole.HISPARSE_SOURCE)
    index_spec = UniformTypeKVCacheSpecs(PAGE_TOKENS, dict(index))
    indexer = KVCacheGroupSpec(list(index), index_spec, block_pool_id=0,
                               enable_prefix_caching=True, enable_kv_transfer=True,
                               role=KVCacheGroupRole.HISPARSE_INDEXER)
    resident_groups = []
    hot_groups = []
    for layers in units:
        unit_page = len(layers) * MAIN_BYTES
        resident_groups.append(KVCacheGroupSpec(
            [layer_name(l) + MAIN_SUFFIX for l in layers],
            HiSparseResidentSpec(PAGE_TOKENS, page_size=unit_page),
            block_pool_id=0, enable_prefix_caching=False, enable_kv_transfer=True))
        hot_groups.append(KVCacheGroupSpec(
            [layer_name(l) + HOT_SUFFIX for l in layers],
            HiSparseHotSpec(PAGE_TOKENS, page_size=unit_page,
                            blocks_per_request=blocks_per_request),
            block_pool_id=0, enable_prefix_caching=False, enable_kv_transfer=False))
    gpu_groups = [indexer, *resident_groups, *hot_groups]
    layers_by_offset = defaultdict(list)
    for group in gpu_groups:
        offset = 0
        for name in group.layer_names:
            layers_by_offset[offset].append(name)
            offset += group.kv_cache_spec.page_size_bytes if not hasattr(group.kv_cache_spec, "kv_cache_specs") else (
                sum(s.page_size_bytes for s in group.kv_cache_spec.kv_cache_specs.values()))
        if offset > stride:
            raise ValueError("group exceeds GPU slab stride")
    host_tensor = KVCacheTensor(size=host_blocks * host_stride, layers=list(main),
                                layer_stride=0, block_stride=host_stride,
                                host_resident=True, block_pool_id=None)
    gpu_tensors = [KVCacheTensor(size=blocks * stride, layers=layers, layer_stride=0,
                                 block_stride=stride, offset=offset, block_pool_id=0)
                   for offset, layers in sorted(layers_by_offset.items())]
    config = KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[host_tensor, *gpu_tensors],
                           kv_cache_groups=[source, *gpu_groups],
                           num_blocks_by_pool=[blocks], hisparse_host_num_blocks=host_blocks,
                           hisparse_host_block_stride=host_stride, hisparse_shared_host_pool=True)
    receipt = dict(tranches=[list(v) for v in units], group_size=group_size,
                   index_page=index_page, resident_page=resident_page, stride=stride,
                   gpu_blocks=blocks, host_blocks=host_blocks,
                   num_groups=len(config.kv_cache_groups), tp=tp)
    return config, receipt
