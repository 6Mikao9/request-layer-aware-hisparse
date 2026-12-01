from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock

from runtime.elastic_kv import ElasticKV, RESIDENT, allocated_backup_ready


class AllocatedHostWritebackTests(unittest.TestCase):
    def check(self, slots, records, active, seqs, allocated):
        return allocated_backup_ready(slots, records, active, seqs, allocated,
                                      page_size=128, table_width=512)

    def test_nonuniform_records_and_page_edge(self):
        self.assertTrue(self.check([2, 0], [127, 255], [2, 0], [129, 257], [256, 0, 128]))
        self.assertFalse(self.check([2, 0], [128, 255], [2, 0], [130, 257], [256, 0, 128]))
        self.assertTrue(self.check([2, 0], [128, 255], [2, 0], [130, 257], [256, 0, 256]))

    def test_skip_unknown_length_negative_record_and_reused_slot(self):
        self.assertFalse(self.check([0], [20], [0, 2], [22, 17], [128, 0, 128]))
        self.assertFalse(self.check([0], [20], [0], [], [128]))
        self.assertFalse(self.check([0], [-1], [0], [1], [128]))
        self.assertFalse(self.check([0], [20], [0], [22], [0]))
        self.assertTrue(self.check([0], [20], [0], [22], [128]))

    def fixture(self):
        device = SimpleNamespace(type="cuda")
        cpu = SimpleNamespace(type="cpu")
        allocated = Allocated([128, 0, 256], cpu)
        table = MagicMock(ndim=2, shape=(3, 512), dtype="long", device=device)
        kv = ElasticKV.__new__(ElasticKV)
        kv.ratio, kv.rows, kv.device = 1, SimpleNamespace(kind="mha"), device
        kv.c = SimpleNamespace(req_to_host_pool=table, req_to_host_pool_allocated_len=allocated,
                               mem_pool_device=SimpleNamespace(page_size=128))
        kv.torch = SimpleNamespace(int64="long")
        slots, seqs = (SimpleNamespace(shape=(2,), dtype="long", device=device) for _ in range(2))
        return kv, slots, seqs

    def test_fast_path_passes_existing_device_inputs_without_host_reads(self):
        kv, device_slots, device_seqs = self.fixture()
        kv.write_through = Mock()
        self.assertTrue(kv.try_allocated_writeback([2, 0], [210, 40], [2, 0], [212, 42],
                                                   device_seqs, device_slots))
        kv.write_through.assert_called_once_with([2, 0], [210, 40], None,
                                                allocated_inputs=(device_slots, device_seqs))
        kv.c.req_to_host_pool.__getitem__.assert_not_called()
        self.assertFalse(kv.try_allocated_writeback([2], [210], [2, 0], [212, 42],
                                                    device_seqs, device_slots))
        self.assertFalse(kv.try_allocated_writeback([2, 0], [256, 40], [2, 0], [258, 42],
                                                    device_seqs, device_slots))
        self.assertEqual(kv.write_through.call_count, 1)

    def test_no_copy_path_updates_hosted_watermark_without_cuda_gather(self):
        kv, device_slots, device_seqs = self.fixture()
        kv.managed, kv.written, kv.through, kv.hosted = (0,), [RESIDENT], False, {2: 209, 0: 44}
        self.assertTrue(kv.try_allocated_writeback([2, 0], [210, 40], [2, 0], [212, 42],
                                                   device_seqs, device_slots))
        self.assertEqual(kv.hosted, {2: 211, 0: 44})
        kv.c.req_to_host_pool.__getitem__.assert_not_called()


class Allocated(list):
    ndim = 1

    def __init__(self, values, device):
        super().__init__(values)
        self.device = device
