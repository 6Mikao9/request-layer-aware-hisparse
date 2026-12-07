"""Stable per-tranche MiniMax HMA layout for the pinned vLLM builder."""
from collections import defaultdict
from dataclasses import replace
import re

from runtime.vllm_layer_layout import validate_config

LAYERS = 60
MAIN_PAGE = 65536
INDEX_PAGE = 32768
NAME = re.compile(r"^(?P<base>(?:.*\.)?layers\.(?P<layer>[0-9]+)\.self_attn\.attn)(?P<suffix>\.(?:hisparse_resident|hisparse_hot|index_cache))?$")


def _page(group, name):
    spec = group.kv_cache_spec
    return getattr(spec, "kv_cache_specs", {}).get(name, spec).page_size_bytes


def _names(groups, suffix, page):
    result = {}
    for group in groups:
        if group.block_pool_id != 0:
            raise ValueError("dynamic GPU groups must share native pool zero")
        for name in group.layer_names:
            m = NAME.fullmatch(name)
            if (m is None or m["suffix"]!=suffix or int(m["layer"]) in result
                    or _page(group,name)!=page):
                raise ValueError(f"unsupported MiniMax dynamic group: name={name}, expected_suffix={suffix}, "
                                 f"page_bytes={_page(group,name)}, expected_page_bytes={page}")
            result[int(m["layer"])] = (name,group)
    if set(result)!=set(range(LAYERS)):
        raise ValueError("expected all MiniMax layers in every dynamic role")
    return result


def repack_dynamic_config(config, layer_order, group_size=5, *, available_memory=None,
                          profiling_blocks=None, vllm_config=None):
    """Return a replaced cache config and auditable GPU layout receipt."""
    order = list(layer_order)
    if (type(group_size) is not int or group_size<1 or LAYERS%(2*group_size)
            or any(type(i) is not int for i in order) or sorted(order)!=list(range(LAYERS))):
        raise ValueError("need a complete MiniMax order and evenly packed tranches")
    if vllm_config is not None:
        validate_config(vllm_config,graph_profile=profiling_blocks is not None)
    groups = config.kv_cache_groups
    source = [g for g in groups if g.role.value=="hisparse_source"]
    index = [g for g in groups if g.role.value=="hisparse_indexer"]
    resident = [g for g in groups if type(g.kv_cache_spec).__name__=="HiSparseResidentSpec"]
    hot = [g for g in groups if type(g.kv_cache_spec).__name__=="HiSparseHotSpec"]
    if (len(source)!=1 or len(groups)!=len(source)+len(index)+len(resident)+len(hot)
            or not all((index,resident,hot)) or source[0].block_pool_id is not None
            or not config.hisparse_host_num_blocks
            or config.num_blocks_by_pool!=[config.num_blocks]):
        raise ValueError("expected native full-layer MiniMax HMA configuration")
    src = source[0]
    if (len(src.layer_names)!=LAYERS or len(set(src.layer_names))!=LAYERS
            or any(_page(src,name)!=MAIN_PAGE for name in src.layer_names)):
        raise ValueError("expected native 60-layer host source")
    names = (_names(index,".index_cache",INDEX_PAGE),_names(resident,".hisparse_resident",MAIN_PAGE),
             _names(hot,".hisparse_hot",MAIN_PAGE))
    bases = {m["base"] for name in src.layer_names if (m:=NAME.fullmatch(name)) and m["suffix"] is None}
    for role in names:
        if {NAME.fullmatch(name)["base"] for name,_ in role.values()}!=bases:
            raise ValueError("source layer identities differ across native HMA groups")
    for name_map in names:
        for name,g in name_map.values():
            spec = getattr(g.kv_cache_spec,"kv_cache_specs",{}).get(name,g.kv_cache_spec)
            if spec.block_size!=128:
                raise ValueError("expected MiniMax 128-token pages")

    def regroup(mapping, width, uniform=False):
        output = []
        for begin in range(0,LAYERS,width):
            items = [mapping[i] for i in order[begin:begin+width]]
            layer_names = [name for name,_ in items]
            base = items[0][1]
            spec = base.kv_cache_spec
            if uniform:
                per_layer = {name:g.kv_cache_spec.kv_cache_specs[name] for name,g in items}
                spec = replace(spec,kv_cache_specs=per_layer)
            elif any(other.kv_cache_spec!=spec for _,other in items):
                raise ValueError("mixed native main cache spec inside tranche")
            output.append(replace(base,layer_names=layer_names,kv_cache_spec=spec))
        return output

    index_groups = regroup(names[0],2*group_size,True)
    resident_groups = regroup(names[1],group_size)
    hot_groups = regroup(names[2],group_size)
    gpu_groups = index_groups+resident_groups+hot_groups
    stride = group_size*MAIN_PAGE
    gpu_tensors = [t for t in config.kv_cache_tensors if not t.host_resident]
    host_tensors = [t for t in config.kv_cache_tensors if t.host_resident]
    if (not gpu_tensors or {t.block_pool_id for t in gpu_tensors}!={0}
            or len({(t.size,t.block_stride) for t in gpu_tensors})!=1
            or any(t.size!=config.num_blocks*t.block_stride for t in gpu_tensors)
            or sorted(name for t in gpu_tensors for name in t.layers)!=
               sorted(name for g in gpu_groups for name in g.layer_names)
            or sorted(name for t in host_tensors for name in t.layers)!=sorted(src.layer_names)):
        raise ValueError("unexpected backing for native HMA groups")
    old_bytes = gpu_tensors[0].size
    budget = old_bytes if available_memory is None else available_memory
    if type(budget) is not int or budget<0:
        raise ValueError("expected explicit nonnegative byte budget")
    if profiling_blocks is not None:
        if type(profiling_blocks) is not int or profiling_blocks!=config.num_blocks or available_memory!=0:
            raise ValueError("temporary graph profiling must retain the native block override")
        blocks = profiling_blocks
    else:
        blocks = budget//stride
    if blocks<1:
        raise ValueError("dynamic KV layout admits no GPU blocks")

    layers_by_offset = defaultdict(list)
    used = []
    for group in gpu_groups:
        offset = 0
        for name in group.layer_names:
            layers_by_offset[offset].append(name)
            offset += _page(group,name)
        if offset!=stride:
            raise ValueError("dynamic GPU group does not exactly fill the stride")
        used.append(offset)
    tensors = host_tensors + [replace(gpu_tensors[0],layers=layers,offset=offset,layer_stride=0,
                                      block_stride=stride,size=blocks*stride)
                              for offset,layers in sorted(layers_by_offset.items())]
    result = replace(config,num_blocks=blocks,num_blocks_by_pool=[blocks],kv_cache_tensors=tensors,
                     kv_cache_groups=[src,*gpu_groups])
    first_resident = 1+len(index_groups)
    first_hot = first_resident+len(resident_groups)
    receipt = dict(stride_bytes=stride,budget_bytes=budget,gpu_backing_bytes=blocks*stride,
                   group_used_bytes=used,block_count=blocks,profiling=profiling_blocks is not None,
                   index_group_ids=list(range(1,first_resident)),
                   resident_group_ids=list(range(first_resident,first_hot)),
                   hot_group_ids=list(range(first_hot,first_hot+len(hot_groups))),
                   layer_order=order,group_size=group_size)
    return result,receipt
