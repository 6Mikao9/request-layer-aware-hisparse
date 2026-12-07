"""Startup layout for GLM DSA. The logical selector is shared across both KV domains."""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import re


@dataclass(frozen=True)
class Placement:
    family: str
    layers: int
    hot: frozenset[int]

    @classmethod
    def parse(cls, data):
        if set(data) != {"version", "family", "layer_count", "offload_layers"}:
            raise ValueError("invalid GLM layer manifest fields")
        n = data["layer_count"]
        ids = data["offload_layers"]
        if (type(data["version"]) is not int or data["version"] != 1
                or data["family"] not in ("glm51", "glm53") or type(n) is not int or n < 2
                or type(ids) is not list or not 0 < len(ids) < n
                or any(type(i) is not int or not 0 <= i < n for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("expected a mixed GLM mask with unique physical layer IDs")
        return cls(data["family"], n, frozenset(ids))

    def layer_id(self, name):
        match = re.fullmatch(r"(?:[\w]+\.)*layers\.(\d+)\.self_attn(?:\.[\w]+)*", name)
        if match is None or int(match[1]) >= self.layers:
            raise ValueError(f"invalid GLM attention name {name!r}")
        return int(match[1])

    def owners(self, cfg):
        hf = cfg.model_config.hf_text_config
        if (hf.num_hidden_layers != self.layers or hf.model_type != "glm_moe_dsa"
                or (hf.kv_lora_rank, hf.qk_rope_head_dim, hf.index_head_dim, hf.index_topk)
                != (512, 64, 128, 2048)):
            raise ValueError("GLM manifest disagrees with checkpoint architecture")
        types = getattr(hf, "indexer_types", None)
        if types is None and self.family == "glm51":
            types = ["full"] * self.layers
        if (not isinstance(types, (tuple, list)) or len(types) != self.layers
                or types[0] != "full" or set(types) - {"full", "shared"}):
            raise ValueError("invalid checkpoint indexer_types")
        if self.family == "glm51" and "shared" in types:
            raise ValueError("GLM-5.1 checkpoint has unexpected shared selectors")
        owners = []
        for layer, kind in enumerate(types):
            owners.append(layer if kind == "full" else owners[-1])
        return tuple(owners)


@lru_cache(maxsize=1)
def policy():
    return Placement.parse(json.loads(Path(os.environ["VLLM_GLM_LAYER_CONFIG"]).read_bytes()))


def check_config(cfg):
    plan = policy()
    owners = plan.owners(cfg)
    p = cfg.parallel_config
    if (p.tensor_parallel_size not in (4, 8) or p.world_size != p.tensor_parallel_size or p.pipeline_parallel_size != 1
            or p.decode_context_parallel_size != 1 or p.prefill_context_parallel_size != 1
            or cfg.speculative_config is not None or cfg.cache_config.enable_prefix_caching
            or cfg.attention_config.hisparse_config is None
            or cfg.cache_config.cache_dtype not in ("auto", "bfloat16")
            or str(cfg.model_config.dtype) != "torch.bfloat16" or cfg.cache_config.block_size != 64):
        raise ValueError("GLM mixed MLA port requires TP4/TP8 BF16, native HiSparse, 64-token pages")
    return plan, owners


def split_main_specs(cfg, sources, indexes, regular):
    from vllm.v1.kv_cache_interface import (
        KVCacheGroupSpec, MLAAttentionSpec, SparseCacheRole, UniformTypeKVCacheSpecs,
    )
    plan, owners = check_config(cfg)
    main = sorted((plan.layer_id(n), n, s) for n, s in sources.items())
    if regular or [i for i, n, s in main] != list(range(plan.layers)):
        raise ValueError("expected one main MLA spec per physical GLM layer")
    leaders = [i for i, owner in enumerate(owners) if owner == i]
    if sorted(plan.layer_id(name) for name in indexes) != leaders or any(
        not isinstance(s, MLAAttentionSpec) or s.cache_role != SparseCacheRole.INDEXER
        for s in indexes.values()
    ):
        raise ValueError("runtime index-plane allocation disagrees with GLM checkpoint owners")
    for i, name, s in main:
        if (type(s) is not MLAAttentionSpec or s.cache_role != SparseCacheRole.SPARSE
                or bool(s.is_index_group_leader) != (owners[i] == i) or s.num_kv_heads != 1
                or s.head_size != 576 or str(s.dtype) != "torch.bfloat16" or s.block_size != 64):
            raise ValueError(f"unrecognized MLA main cache for {name}")
    for resident in resident_groups(main, owners, plan.hot, sum(s.page_size_bytes for s in indexes.values())):
        uniform = UniformTypeKVCacheSpecs.from_specs(resident)
        if uniform is None:
            raise ValueError("GLM full-history layers require uniform allocation geometry")
        regular.append(KVCacheGroupSpec(list(resident), uniform, block_pool_id=0,
                                        enable_prefix_caching=False, enable_kv_transfer=True))
    return {name: s for i, name, s in main if i in plan.hot}


def resident_groups(main, owners, offloaded, index_page_bytes):
    """Pack complete resident selector units against the same page budget as native HMA."""
    units = {}
    for layer, name, spec in main:
        if layer not in offloaded:
            units.setdefault(owners[layer], {})[name] = spec
    group, size = {}, 0
    for unit in units.values():
        addition = sum(s.page_size_bytes for s in unit.values())
        if group and size + addition > index_page_bytes:
            yield group
            group, size = {}, 0
        group.update(unit)
        size += addition
    if group:
        yield group


def hot_units(cfg, sources, gpu_block_size):
    """Partition by the *original logical owner*, even when that owner is resident."""
    plan, owners = check_config(cfg)
    units = {}
    for name, spec in sorted(sources.items(), key=lambda item: plan.layer_id(item[0])):
        layer = plan.layer_id(name)
        units.setdefault(owners[layer], []).append((
            name + ".hisparse_hot", spec.copy_with_new_block_size(gpu_block_size)))
    return list(units.values())


def verify_layout(cfg, layout):
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec, KVCacheGroupRole
    plan, owners = check_config(cfg)
    expected = dict(full=set(range(plan.layers)) - plan.hot, host=plan.hot,
                    index={i for i, o in enumerate(owners) if o == i},
                    resident=plan.hot, hot=plan.hot)
    seen = {key: [] for key in expected}
    allocations = {}
    for gid, group in enumerate(layout.kv_cache_groups):
        spec = group.kv_cache_spec
        if group.role == KVCacheGroupRole.HISPARSE_SOURCE:
            kind = "host"
        elif group.role == KVCacheGroupRole.HISPARSE_INDEXER:
            kind = "index"
        elif isinstance(spec, HiSparseHotSpec):
            kind = "hot"
        elif isinstance(spec, HiSparseResidentSpec):
            kind = "resident"
        else:
            kind = "full"
        if group.block_pool_id != (None if kind == "host" else 0):
            raise ValueError(f"incorrect allocator for GLM {kind} group")
        for name in group.layer_names:
            layer = plan.layer_id(name)
            seen[kind].append(layer)
            if kind in ("hot", "resident", "full"):
                owner = owners[layer]
                if allocations.setdefault((kind, owner), gid) != gid:
                    raise ValueError(f"GLM {kind} views for owner {owner} have different block tables")
    if any(sorted(ids) != sorted(expected[kind]) for kind, ids in seen.items()):
        raise ValueError("GLM layout allocation does not match the requested placement")
    device_sizes = {t.size for t in layout.kv_cache_tensors if not t.host_resident}
    if len(device_sizes) != 1 or layout.num_blocks_by_pool != [layout.num_blocks]:
        raise ValueError("GLM groups must alias one physical GPU pool")
    host_bytes = layout.hisparse_host_block_stride * layout.hisparse_host_num_blocks
    return dict(layers={kind: sorted(ids) for kind, ids in seen.items()},
                owner_by_layer=list(owners), gpu_bytes_per_rank=device_sizes.pop(),
                host_bytes_per_pool=host_bytes, shared_host=layout.hisparse_shared_host_pool)


def max_request_bytes(cfg, groups, build):
    # Count native packed block stride for every independent allocation group,
    # including full-history MLA/index layers and the bounded hot working set.
    layout = build(cfg, groups, 1 << 50, 1 << 50, log_layout=False)
    stride = next(t.block_stride for t in layout.kv_cache_tensors if not t.host_resident)
    n = cfg.model_config.max_model_len
    blocks = 0
    for group in layout.kv_cache_groups:
        if group.block_pool_id is not None:
            s = group.kv_cache_spec
            blocks += s.max_num_blocks_per_req(cfg, n)
    return stride * blocks


def reserved_page_bytes(cfg, groups, build):
    layout = build(cfg, groups, 1 << 50, 1 << 50, log_layout=False)
    return next(t.block_stride for t in layout.kv_cache_tensors if not t.host_resident)
