"""Host durability when resident decode skips incremental write-through."""

from runtime.test_elastic_device import H, Rig, RigCase


class ResidentWritebackTests(RigCase):
    def assert_host_history(self, rig, slot, leaving):
        kv, coordinator = rig.rt.kv, rig.c
        for layer in leaving:
            host = coordinator.mem_pool_host.kv_buffer[kv.index[layer]]
            for position in range(kv.live[slot]):
                row = int(coordinator.req_to_host_pool[slot, position])
                self.assertGreaterEqual(row, 0)
                self.assertEqual(
                    rig._read(host, row),
                    rig.expected[rig.uid[slot], layer, position],
                    f"host history for layer {layer}, slot {slot}, position {position}",
                )

    def test_steady_repeated_offload_flushes_skipped_resident_history(self):
        rig = Rig(self, mode="steady", features={"write_through": False})
        short = rig.admit(1, H - 2, direct=True)
        long = rig.admit(2, H + 3, direct=True)
        kv = rig.rt.kv
        for _ in range(3):
            rig.step()

        # The request watermark advances, although layer zero's resident
        # decode records still exist only on the device.
        position = H + 3
        self.assertGreater(kv.hosted[long], position)
        row = int(rig.c.req_to_host_pool[long, position])
        self.assertNotEqual(
            rig._read(rig.c.mem_pool_host.kv_buffer[0], row),
            rig.expected[2, 0, position],
        )
        receipt = rig.move(1)
        self.assertEqual(receipt["detail"]["warm_source"], "host")
        for slot in (short, long):
            self.assert_host_history(rig, slot, (0, 1))

        rig.step()
        rig.step()
        rig.move(0)
        self.assertEqual(rig.rt.level, 0)
        # Backfill must restore every row, including the newest write that was
        # still in the hot buffer when steady decode stopped.
        for slot in (short, long):
            for layer in (0, 1):
                cache = rig.views[layer, rig.part]["resident"]
                for position, row in enumerate(kv.logical_rows(slot, 0, kv.live[slot])):
                    self.assertEqual(
                        rig._read(cache, int(row)),
                        rig.expected[rig.uid[slot], layer, position],
                    )
        rig.finish(short)
        reused = rig.admit(3, 4, direct=True)
        self.assertEqual(reused, short)
        for _ in range(3):
            rig.step()
        rig.move(1)
        for slot in (reused, long):
            self.assert_host_history(rig, slot, (0, 1))
