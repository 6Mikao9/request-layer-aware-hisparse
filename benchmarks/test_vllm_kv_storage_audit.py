"""CPU-only tests of startup storage metadata accounting."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import json
import unittest

from benchmarks.vllm_kv_storage_audit import collect, write_receipt


def tensor(device, pointer, size):
    storage = NS(data_ptr=lambda: pointer, nbytes=lambda: size)
    return NS(device=device, untyped_storage=lambda: storage)


def worker_fixture():
    slab = tensor("cuda:1", 1000, 100)
    hot_alias = tensor("cuda:1", 1040, 60)
    host = tensor("cpu", 1000, 400)
    scratch = tensor("cuda:1", 2000, 8)
    topk = NS(device_topk_rows=scratch, physical_topk_indices=scratch,
              swap_host_physical_rows=None, swap_device_physical_rows=None,
              swap_counts=None, valid_topk_counts=None)
    index_group = NS(shared_topk=topk, device_global_indices=None, lru_init=None,
                     lru_slots=None, swap_stats=None, swap_stats_host=None)
    runtime = NS(hot_backing=slab, hot=NS(cache=hot_alias, attention_cache=slab),
                 host_cache=host, registered_host_pool=host,
                 shared_host_region=NS(_minimax_owner=(1, (0, 1)), total_size_bytes=400),
                 index_group=index_group, hot_block_table=None, request_state_indices=None)
    handle = NS(runtime=runtime, view=NS(cache=slab), block_table=None,
                source_block_table=None, slot_mapping=None, mirror_slot_mapping=None,
                mirror_staging_cache=tensor("cuda:1", 4000, 16), mirror_staging_slots=None,
                local_mirror_source_slots=None, req_id_per_token=None)
    def group(role, name, spec=NS):
        cache_spec = spec()
        cache_spec.block_size = 4
        cache_spec.page_size_bytes = 20
        return NS(role=NS(value=role), layer_names=[name], kv_cache_spec=cache_spec,
                  block_pool_id=None if role == "hisparse_source" else 0)

    cfg = NS(num_blocks=5, hisparse_host_num_blocks=20, hisparse_host_block_stride=20,
             kv_cache_groups=[group("hisparse_source", "source"),
                              group("default", "resident", type("HiSparseResidentSpec", (), {})),
                              group("default", "hot", type("HiSparseHotSpec", (), {})),
                              group("hisparse_indexer", "index")],
             kv_cache_tensors=[NS(block_stride=20, host_resident=False)])
    return NS(kv_cache_config=cfg, kv_caches=[slab, host],
              kv_caches_dict={"resident": slab, "index": slab},
              compilation_config=NS(static_forward_context={"source": NS(hisparse_cache=handle)}))


class KVStorageAuditTest(unittest.TestCase):
    def test_shared_slab_counted_once_and_metadata_separate(self):
        receipt = collect(worker_fixture(), 1)
        self.assertEqual(receipt["gpu_kv_storage_bytes"], 100)
        self.assertEqual(receipt["gpu_configured_bytes"], 100)
        self.assertEqual(receipt["gpu_storage_minus_configured_bytes"], 0)
        self.assertEqual(receipt["gpu_role_backing_bytes"], {
            "hisparse_hot": 100, "hisparse_indexer": 100, "hisparse_resident": 100,
        })
        self.assertEqual(receipt["host_storage_visible_bytes"], 400)
        self.assertEqual(receipt["host_shared_regions"], [{"owner": 1, "bytes": 400}])
        self.assertEqual(receipt["hisparse_metadata_storage_bytes"]["cuda:1"]["bytes"], 8)
        self.assertEqual(receipt["hisparse_kv_staging_storage_bytes"]["cuda:1"]["bytes"], 16)
        self.assertEqual(receipt["cache_groups"][2]["group_id"], 2)
        self.assertEqual(receipt["cache_groups"][2]["spec"], "HiSparseHotSpec")
        self.assertEqual(receipt["cache_groups"][2]["page_bytes"], 20)

    def test_unregistered_hot_storage_counts_toward_actual_bytes(self):
        worker = worker_fixture()
        runtime = worker.compilation_config.static_forward_context["source"].hisparse_cache.runtime
        runtime.hot_backing = tensor("cuda:1", 3000, 64)
        self.assertEqual(collect(worker, 1)["gpu_storage_minus_configured_bytes"], 64)

    def test_ordinary_cache_reports_storage_without_hybrid_stride_assumption(self):
        worker = worker_fixture()
        worker.kv_cache_config.hisparse_host_num_blocks = None
        worker.kv_cache_config.hisparse_host_block_stride = None
        worker.kv_cache_config.kv_cache_groups = [worker.kv_cache_config.kv_cache_groups[3]]
        worker.kv_caches.pop()
        receipt = collect(worker, 1)
        self.assertEqual(receipt["gpu_kv_storage_bytes"], 100)
        self.assertIsNone(receipt["gpu_configured_bytes"])
        self.assertEqual(receipt["host_storage_visible_bytes"], 0)

    def test_writes_once(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            write_receipt(worker_fixture(), 1, path)
            saved = json.loads((path / "kv-storage-rank-1.json").read_text())
            self.assertEqual(saved["rank"], 1)
            with self.assertRaises(FileExistsError):
                write_receipt(worker_fixture(), 1, path)
