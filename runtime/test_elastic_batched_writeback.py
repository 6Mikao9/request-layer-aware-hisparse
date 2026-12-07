"""CPU grouping and bytewise fallback checks for batched MiniMax write-through."""

import unittest

import torch

from runtime.cuda_elastic_batched_writeback_gate import (
    LAYERS,
    assert_bytes,
    create_device_rows,
    create_kv,
    expected_groups,
    positions,
    source_rows,
    states,
)
from runtime.elastic_kv import FLUSHED, RESIDENT


class BatchedWritebackTests(unittest.TestCase):
    def test_grouping_matches_per_layer_for_sparse_masks_and_ignores_flushed(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        device = torch.device("cpu")
        source = create_device_rows(device)
        slots, records, destinations = positions()
        host_rows = torch.tensor(destinations)

        for through in (False, True):
            candidate = create_kv(device, source, through=through, grouped=True)
            reference = create_kv(device, source, through=through, grouped=False)
            original = candidate.rows.d2h_many
            groups_seen, copied = [], []
            fallback = candidate.rows.d2h

            def observe(indices, rows, host):
                groups_seen.append((tuple(indices), rows.tolist(), host.tolist()))
                return original(indices, rows, host)

            def reference_copy(index, rows, host):
                copied.append(index)
                return fallback(index, rows, host)

            candidate.rows.d2h_many = observe
            candidate.rows.d2h = reference_copy
            for amount in (32, 40, 32):
                with self.subTest(through=through, offloaded=amount):
                    groups_seen.clear()
                    copied.clear()
                    written = states(amount)
                    expected = expected_groups(written, through)
                    wanted = [(selected, source_rows(slots, records, key), destinations)
                              for key, selected in expected.items() if selected]
                    for part, buffers in enumerate(source):
                        for index, tensor in enumerate(buffers):
                            tensor[:, 0, 0] = torch.arange(tensor.shape[0]) % 41 + index - 59 + 5 * part
                    for kv in (candidate, reference):
                        kv.written = list(written)
                        for buffers in (kv.rows.host.k_buffer, kv.rows.host.v_buffer):
                            for tensor in buffers:
                                tensor.fill_(-99)
                        kv.write_through(slots, records, host_rows)
                    self.assertCountEqual(groups_seen, wanted)
                    self.assertCountEqual(copied, [i for indices in expected.values() for i in indices])
                    self.assertEqual(candidate.hosted, {slot: record + 1 for slot, record in zip(slots, records)})
                    self.assertEqual(candidate.rows._backup_ptrs, {})
                    for target, stock in zip(
                            (candidate.rows.host.k_buffer, candidate.rows.host.v_buffer),
                            (reference.rows.host.k_buffer, reference.rows.host.v_buffer), strict=True):
                        for i in range(LAYERS):
                            assert_bytes(target[i], stock[i])
                            if written[i] == FLUSHED or written[i] == RESIDENT and not through:
                                self.assertTrue(torch.all(target[i] == -99))

    def test_no_active_group_does_not_copy_or_touch_host(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        device = torch.device("cpu")
        candidate = create_kv(device, create_device_rows(device), through=False, grouped=True)
        candidate.written = [FLUSHED, RESIDENT] * (LAYERS // 2)
        seen = []
        candidate.rows.d2h_many = lambda *args: seen.append(args)
        candidate.write_through([3], [12], torch.tensor([5]))
        self.assertEqual(seen, [])
        self.assertEqual(candidate.hosted, {3: 13})
        self.assertTrue(torch.all(candidate.rows.host.k_buffer[0] == -99))
