"""GLM-5.3 dynamic HMA config builder (fork runtime hook).

Called from the patched vLLM _get_hisparse_hma_config when
VLLM_GLM_DYNAMIC_CONFIG is set. Reuses the real MLAAttentionSpec objects from
the model instead of inventing them, so page sizes match the checkpoint.
"""
from collections import defaultdict
import json
import logging
import re

from runtime.vllm_glm_dynamic_config import load_config

LOG = logging.getLogger("vllm.hisparse.glm_dynamic")
LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _layer(name):
    match = LAYER.search(name)
    if match is None:
        raise ValueError(f"dynamic GLM layout requires physical layer names: {name!r}")
    return int(match[1])


def _page(spec):
    return int(getattr(spec, "page_size_bytes"))


def _uniform(block_size, specs):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    merged = UniformTypeKVCacheSpecs(block_size, {name: spec for name, spec in specs.items()})
    return merged


def dynamic_hisparse_hma_config(vllm_config, groups, available_memory, host_budget, *,
                                indexer_specs=None, source_specs=None, regular_groups=None,
                                log_layout=True):
    from vllm.v1.kv_cache_interface import (
        HiSparseHotSpec, HiSparseResidentSpec, KVCacheConfig, KVCacheGroupSpec,
        KVCacheGroupRole, KVCacheTensor,
    )
    config = load_config()
    order = tuple(config["layer_order"])
    group_size = config["group_size"]
    if regular_groups:
        raise ValueError("GLM dynamic layout cannot mix regular GPU-resident groups")
    if source_specs is None or indexer_specs is None:
        raise ValueError("GLM dynamic layout needs the pre-split source/indexer specs")
    if any(_layer(name) not in set(order) for name in source_specs):
        raise ValueError("source specs contain layers outside the dynamic order")
    if len(source_specs) != 78:
        raise ValueError(f"GLM dynamic layout requires 78 source layers, got {len(source_specs)}")
    block_size = int(vllm_config.cache_config.block_size)
    if block_size != 64:
        raise ValueError("GLM dynamic layout requires 64-token pages")
    hisparse = vllm_config.attention_config.hisparse_config
    device_buffer = int(hisparse.device_buffer_size)
    blocks_per_request = (device_buffer + block_size - 1) // block_size
    main_page = {_layer(name): _page(spec) for name, spec in source_specs.items()}
    if len(set(main_page.values())) != 1:
        raise ValueError("GLM dynamic layout requires one main page width")
    page_bytes = next(iter(main_page.values()))
    index_page_bytes = sum(_page(spec) for spec in indexer_specs.values())
    tranches = [order[start:start + group_size] for start in range(0, 78, group_size)]
    if sum(len(t) for t in tranches) != 78:
        raise ValueError("dynamic tranches do not cover 78 layers")
    stride = index_page_bytes + 2 * sum(main_page[l] for l in range(78))
    blocks = available_memory // stride
    if blocks < 1:
        raise ValueError("GLM dynamic layout admits no GPU block")
    host_stride = sum(main_page.values())
    host_blocks = host_budget // host_stride
    if host_blocks < 1:
        raise ValueError("GLM dynamic host pool too small")
    source = KVCacheGroupSpec(
        sorted(source_specs), _uniform(block_size, source_specs), block_pool_id=None,
        enable_kv_transfer=False, role=KVCacheGroupRole.HISPARSE_SOURCE)
    indexer = KVCacheGroupSpec(
        sorted(indexer_specs), _uniform(block_size, indexer_specs), block_pool_id=0,
        enable_prefix_caching=True, enable_kv_transfer=True, role=KVCacheGroupRole.HISPARSE_INDEXER)
    resident_groups = []
    hot_groups = []
    for tranche in tranches:
        unit_page = sum(main_page[l] for l in tranche)
        resident_groups.append(KVCacheGroupSpec(
            [f"model.layers.{l}.self_attn.attn.hisparse_resident" for l in tranche],
            HiSparseResidentSpec(block_size, page_size=unit_page),
            block_pool_id=0, enable_prefix_caching=False, enable_kv_transfer=True))
        hot_groups.append(KVCacheGroupSpec(
            [f"model.layers.{l}.self_attn.attn.hisparse_hot" for l in tranche],
            HiSparseHotSpec(block_size, page_size=unit_page, blocks_per_request=blocks_per_request),
            block_pool_id=0, enable_prefix_caching=False, enable_kv_transfer=False))
    gpu_groups = [indexer, *resident_groups, *hot_groups]
    layers_by_offset = defaultdict(list)
    for group in gpu_groups:
        offset = 0
        for name in group.layer_names:
            layers_by_offset[offset].append(name)
            if name in indexer_specs:
                offset += indexer_specs[name].page_size_bytes
            else:
                layer = _layer(name)
                offset += main_page[layer]
        if offset > stride:
            raise ValueError("dynamic GPU group exceeds the slab stride")
    tensors = [KVCacheTensor(size=host_blocks * host_stride, layers=sorted(source_specs),
                             layer_stride=0, block_stride=host_stride, host_resident=True,
                             block_pool_id=None)]
    tensors += [KVCacheTensor(size=blocks * stride, layers=layers, layer_stride=0,
                              block_stride=stride, offset=offset, block_pool_id=0)
                for offset, layers in sorted(layers_by_offset.items())]
    layout = KVCacheConfig(num_blocks=blocks, kv_cache_tensors=tensors,
                           kv_cache_groups=[source, *gpu_groups],
                           num_blocks_by_pool=[blocks], hisparse_host_num_blocks=host_blocks,
                           hisparse_host_block_stride=host_stride, hisparse_shared_host_pool=True)
    if log_layout:
        LOG.info("%s", json.dumps(dict(event="glm53_dynamic_layout", group_size=group_size,
                                       tranches=len(tranches), stride_bytes=stride,
                                       gpu_blocks=blocks, host_blocks=host_blocks)))
    return layout



def owner_by_layer(layer_order, offload_count):
    """Owners whose unit layers are covered by the first offload_count layers."""
    order = tuple(layer_order)
    if offload_count < 0 or offload_count > len(order):
        raise ValueError("offload count out of range")
    offloaded = set(order[:offload_count])
    return frozenset(offloaded)
