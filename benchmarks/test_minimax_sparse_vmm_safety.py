import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import minimax_sparse_vmm_safety as safety


class MiniMaxSparseVmmOverlayTest(unittest.TestCase):
    def test_materializes_only_kernel_path_and_leaves_stock_tree_intact(self):
        raw = safety.ANCHOR + b"\n" + safety.OLD + b"\nelif PAGED_CONTIG:\n    pass\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stock = root / "stock"
            original = stock / safety.SOURCE
            original.parent.mkdir(parents=True)
            original.write_bytes(raw)
            sibling = original.with_name("other.py")
            sibling.write_bytes(b"unmodified sibling")
            vendor = stock / "kernels/vendor"
            vendor.mkdir()
            (vendor / "module.py").write_bytes(b"unmodified sibling directory")
            before = {path.relative_to(stock): path.read_bytes()
                      for path in stock.rglob("*") if path.is_file()}
            overlay = root / "overlay"
            package = overlay / "sglang"
            package.mkdir(parents=True)
            mirror = package / "kernels"
            try:
                mirror.symlink_to(stock / "kernels", target_is_directory=True)
            except OSError as error:
                if getattr(error, "winerror", None) != 1314:
                    raise
                self.skipTest("Windows account lacks symlink creation privileges")
            target = package / safety.SOURCE

            source_hash = hashlib.sha256(raw).hexdigest()
            with patch.object(safety, "PIN", source_hash):
                changed = raw + b"# changed\n"
                original.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "unrecognized pinned"):
                    safety.apply_overlay(overlay)
                self.assertTrue(mirror.is_symlink())
                self.assertEqual(original.read_bytes(), changed)
                self.assertEqual(target.read_bytes(), changed)

                original.write_bytes(raw)
                receipt = safety.apply_overlay(overlay)
            self.assertEqual(target.read_bytes(), raw.replace(safety.OLD, safety.NEW))
            self.assertEqual(receipt, dict(source_sha256=source_hash,
                                           patched_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
            self.assertFalse(target.is_symlink())
            self.assertFalse(mirror.is_symlink())
            self.assertTrue(target.with_name(sibling.name).is_symlink())
            self.assertEqual(target.with_name(sibling.name).resolve(), sibling)
            self.assertTrue((mirror / vendor.name).is_symlink())
            self.assertEqual((mirror / vendor.name).resolve(), vendor)
            after = {path.relative_to(stock): path.read_bytes()
                     for path in stock.rglob("*") if path.is_file()}
            self.assertEqual(before, after)

    def test_replaces_a_hard_link_without_changing_stock_file(self):
        raw = safety.ANCHOR + b"\n" + safety.OLD + b"\nelif PAGED_CONTIG:\n    pass\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original.py"
            original.write_bytes(raw)
            overlay = root / "overlay"
            target = overlay / "sglang" / safety.SOURCE
            target.parent.mkdir(parents=True)
            os.link(original, target)
            with patch.object(safety, "PIN", hashlib.sha256(raw).hexdigest()):
                safety.apply_overlay(overlay)
            self.assertEqual(target.read_bytes(), raw.replace(safety.OLD, safety.NEW))
            self.assertEqual(original.read_bytes(), raw)
            self.assertFalse(target.samefile(original))

    def test_patch_changes_only_hisparse_slot_translation(self):
        # The same expression also exists in the ordinary slot-lookup branch.
        raw = (b"if HAS_HISPARSE_SLOTS:\n    " + safety.ANCHOR + b"\n    "
               + safety.OLD + b"\nelif PAGED_CONTIG:\n    pass\nelse:\n    "
               + safety.OLD + b"\n")
        with patch.object(safety, "PIN", hashlib.sha256(raw).hexdigest()):
            result = safety.patch_source(raw)
            self.assertEqual(result, raw.replace(safety.OLD, safety.NEW, 1))
            with self.assertRaisesRegex(ValueError, "unrecognized pinned"):
                safety.patch_source(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "unrecognized pinned"):
                safety.patch_source(result)

    def test_negative_slot_uses_first_row_and_legal_slots_are_unchanged(self):
        max_slots = 512
        mapped_rows = 256
        self.assertGreaterEqual((-1 + max_slots) % max_slots, mapped_rows)
        self.assertEqual(max(-1, 0) % max_slots, 0)
        for slot in range(max_slots):
            self.assertEqual(max(slot, 0) % max_slots, (slot + max_slots) % max_slots)


if __name__ == "__main__":
    unittest.main()
