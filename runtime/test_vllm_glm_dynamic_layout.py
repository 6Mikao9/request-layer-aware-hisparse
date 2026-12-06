from dataclasses import dataclass, field, replace
from enum import Enum
import unittest

from runtime import vllm_glm_dynamic_layout as layout
from runtime import vllm_glm_dynamic_manifest as dm
from runtime.test_vllm_glm_dynamic_manifest import OWNERS, checkpoint

MAIN, INDEX = 73728, 8448
NATIVE_STRIDE = 4 * MAIN


class Role(Enum):
    SOURCE = "hisparse_source"
    INDEXER = "hisparse_indexer"


@dataclass(frozen=True)
class MLAAttentionSpec:
    block_size: int
    page_size_bytes: int


@dataclass(frozen=True)
class UniformTypeKVCacheSpecs:
    block_size: int
    kv_cache_specs: dict

    @property
    def page_size_bytes(self):
        return sum(spec.page_size_bytes for spec in self.kv_cache_specs.values())


@dataclass(frozen=True)
class HiSparseResidentSpec:
    block_size: int
    page_size: int

    @property
    def page_size_bytes(self):
        return self.page_size


@dataclass(frozen=True)
class HiSparseHotSpec:
    block_size: int
    page_size: int
    blocks_per_request: int

    @property
    def page_size_bytes(self):
        return self.page_size


@dataclass(frozen=True)
class Group:
    layer_names: list
    kv_cache_spec: object
    block_pool_id: int | None
    role: Role | None = None


@dataclass(frozen=True)
class Tensor:
    size: int
    layers: list
    layer_stride: int
    block_stride: int
    offset: int = 0
    host_resident: bool = False
    block_pool_id: int | None = 0


@dataclass(frozen=True)
class Config:
    num_blocks: int
    kv_cache_tensors: list
    kv_cache_groups: list
    num_blocks_by_pool: list
    hisparse_host_num_blocks: int
    hisparse_host_block_stride: int
    hisparse_shared_host_pool: bool = True
    extra: dict = field(default_factory=dict)


def name(layer, suffix=""):
    return f"model.layers.{layer}.self_attn.attn{suffix}"


def native_config(budget=22764257280, host_blocks=20000):
    """Shape of the pinned builder: selector-unit resident/hot groups in a 294,912 B stride."""
    units = [[0, 1]] + [list(range(start, start + 4)) for start in range(2, 78, 4)]
    blocks = budget // NATIVE_STRIDE
    source = Group([name(i) for i in range(78)],
                   UniformTypeKVCacheSpecs(64, {name(i): MLAAttentionSpec(64, MAIN) for i in range(78)}),
                   None, Role.SOURCE)
    index = Group([name(i) for i in OWNERS],
                  UniformTypeKVCacheSpecs(64, {name(i): MLAAttentionSpec(64, INDEX) for i in OWNERS}),
                  0, Role.INDEXER)
    resident = [Group([name(i, ".hisparse_resident") for i in unit],
                      HiSparseResidentSpec(64, len(unit) * MAIN), 0) for unit in units]
    hot = [Group([name(i, ".hisparse_hot") for i in unit], HiSparseHotSpec(64, len(unit) * MAIN, 64), 0)
           for unit in units]
    host = [Tensor(MAIN * host_blocks, [name(i)], MAIN * host_blocks, MAIN, host_resident=True,
                   block_pool_id=None) for i in range(78)]
    gpu = [Tensor(blocks * NATIVE_STRIDE, [name(i, ".x")], 0, NATIVE_STRIDE, offset=k * MAIN)
           for k, i in enumerate(range(4))]
    return Config(blocks, host + gpu, [source, index, *resident, *hot], [blocks], host_blocks, 78 * MAIN)


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.manifest = dm.parse(dm.canonical(dm.build(checkpoint())))

    def test_every_layer_gets_its_own_resident_and_hot_group_in_one_page_stride(self):
        config, receipt = layout.repack_dynamic_config(native_config(), self.manifest,
                                                       available_memory=22764257280)
        groups = config.kv_cache_groups
        self.assertEqual(len(groups), 1 + 3 + 78 + 78)
        self.assertEqual(receipt["index_groups"], [list(OWNERS[0:7]), list(OWNERS[7:14]), list(OWNERS[14:21])])
        self.assertEqual(receipt["resident_group_ids"][:2], [4, 5])
        self.assertEqual(receipt["hot_group_ids"][-1], 159)
        for layer in range(78):
            resident = groups[receipt["resident_group_ids"][layer]]
            hot = groups[receipt["hot_group_ids"][layer]]
            self.assertEqual(resident.layer_names, [name(layer, ".hisparse_resident")])
            self.assertEqual(hot.layer_names, [name(layer, ".hisparse_hot")])
            self.assertEqual((resident.kv_cache_spec.page_size, hot.kv_cache_spec.page_size), (MAIN, MAIN))
            self.assertEqual(hot.kv_cache_spec.blocks_per_request, 64)
        self.assertEqual((receipt["stride_bytes"], receipt["gpu_blocks"]), (MAIN, 308760))
        self.assertEqual(config.num_blocks_by_pool, [308760])
        self.assertEqual(receipt["group_used_bytes"][:3], [7 * INDEX] * 3)
        self.assertEqual(receipt["index_block_bytes_per_token_page"], 3 * MAIN)
        self.assertTrue(receipt["int32_rows"] and receipt["int64_byte_offsets"])
        gpu = [t for t in config.kv_cache_tensors if not t.host_resident]
        self.assertEqual([t.offset for t in gpu], [k * INDEX for k in range(7)])
        zero = set(gpu[0].layers)
        self.assertTrue({name(i, ".hisparse_resident") for i in range(78)} <= zero)
        self.assertTrue({name(i, ".hisparse_hot") for i in range(78)} <= zero)
        self.assertEqual(set(gpu[6].layers), {name(OWNERS[6]), name(OWNERS[13]), name(OWNERS[20])})
        self.assertTrue(all(t.size == 308760 * MAIN and t.block_stride == MAIN for t in gpu))
        self.assertEqual(len([t for t in config.kv_cache_tensors if t.host_resident]), 78)

    def test_native_budget_and_profiling_override(self):
        native = native_config()
        _, receipt = layout.repack_dynamic_config(native, self.manifest)
        self.assertEqual(receipt["budget_bytes"], 77190 * NATIVE_STRIDE)
        config, receipt = layout.repack_dynamic_config(native, self.manifest, available_memory=0,
                                                       profiling_blocks=native.num_blocks)
        self.assertTrue(receipt["profiling"])
        self.assertEqual(config.num_blocks, native.num_blocks)
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(native, self.manifest, available_memory=5, profiling_blocks=3)
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(native, self.manifest, available_memory=MAIN - 1)

    def test_page_addresses_alias_resident_and_hot_views(self):
        _, receipt = layout.repack_dynamic_config(native_config(), self.manifest, available_memory=22764257280)
        self.assertEqual(layout.page_address(receipt, 77, 5, 3), 5 * MAIN + 3 * 1152)
        self.assertEqual(layout.attention_row(receipt, 5, 3), 5 * 64 + 3)
        self.assertEqual(layout.attention_row(receipt, 308759, 63), receipt["max_attention_row"])
        for args in ((78, 1, 0), (0, 0, 0), (0, 308760, 0), (0, 1, 64)):
            with self.assertRaises(ValueError):
                layout.page_address(receipt, *args)

    def test_unexpected_native_layouts_are_refused(self):
        native = native_config()
        groups = list(native.kv_cache_groups)
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(replace(native, kv_cache_groups=groups[:-1]), self.manifest)
        bad_index = replace(groups[1], layer_names=groups[1].layer_names[:-1])
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(replace(native, kv_cache_groups=[groups[0], bad_index, *groups[2:]]),
                                         self.manifest)
        hot = groups[-1]
        small = replace(hot, kv_cache_spec=replace(hot.kv_cache_spec, blocks_per_request=32))
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(replace(native, kv_cache_groups=[*groups[:-1], small]), self.manifest)
        foreign = replace(groups[2], block_pool_id=1)
        with self.assertRaises(ValueError):
            layout.repack_dynamic_config(replace(native, kv_cache_groups=[*groups[:2], foreign, *groups[3:]]),
                                         self.manifest)

    def test_index_split_is_balanced_within_the_stride(self):
        self.assertEqual([len(c) for c in layout.split_index(list(range(21)), 8)], [7, 7, 7])
        self.assertEqual([len(c) for c in layout.split_index(list(range(17)), 8)], [6, 6, 5])
        self.assertEqual(MAIN // INDEX, dm.INDEX_OWNERS_PER_BLOCK)


if __name__ == "__main__":
    unittest.main()
