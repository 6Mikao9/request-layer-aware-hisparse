import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runtime.compat import minimax_sm80_marlin as marlin


class MarlinLayoutTests(unittest.TestCase):
    def test_tile_alignment_prefers_smaller_family(self):
        self.assertEqual(marlin.padded_shape(65, 64), (128, 64))
        self.assertEqual(marlin.padded_shape(50, 96), (64, 128))
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            marlin.padded_shape(65, 63)

    def test_pack_and_e8m0_permutation_match_reference(self):
        import torch

        n, k = 65, 96
        raw_weight = (torch.arange(n * k) % 251).to(torch.uint8).reshape(n, k)
        weight = raw_weight.view(torch.float8_e4m3fn)
        scale = (torch.arange(n * (k // 32)) % 255).to(torch.uint8).reshape(n, -1)
        packed, scales, padded = marlin.prepare_inputs(weight, scale)
        self.assertEqual(padded, (128, 128))

        raw_padded = torch.zeros(padded, dtype=torch.uint8)
        raw_padded[:n, :k] = raw_weight
        expected_weight = raw_padded.view(torch.int32).T.contiguous()
        torch.testing.assert_close(packed, expected_weight)

        # Independent reference path from C: numeric E8M0 to float32, padding,
        # the groupwise 8x8 transpose and four-lane interleave, then E8M0 cast.
        floats = torch.zeros((padded[1] // 32, padded[0]))
        floats[:k // 32, :n] = scale.view(torch.float8_e8m0fnu).float().T
        groupwise = floats.reshape(-1, 8, 8).transpose(1, 2).reshape(-1, 4)
        interleaved = groupwise[:, [0, 2, 1, 3]].reshape(-1, padded[0])
        expected = interleaved.to(torch.float8_e8m0fnu).view(torch.uint8)
        torch.testing.assert_close(scales.view(torch.uint8), expected)
        with self.assertRaisesRegex(ValueError, "raw E8M0"):
            marlin.prepare_inputs(weight, scale[:, :-1])

    def test_bias_is_padded_and_permuted_without_modifying_original(self):
        import torch

        bias = torch.arange(33, dtype=torch.bfloat16)
        result = marlin._prepare_bias(bias, 33, 64)
        self.assertEqual(result[:8].tolist(), [0, 1, 8, 9, 16, 17, 24, 25])
        self.assertEqual(result[32:36].tolist(), [32, 0, 0, 0])
        self.assertEqual(bias.shape, (33,))

    def test_live_loader_and_adapter_both_require_explicit_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "explicit"):
                marlin.load_c_ops("unused")
            with self.assertRaisesRegex(RuntimeError, "explicit"):
                marlin.projection_class(repack=None, gemm=None, use_fp32_reduce=True)

    def test_extension_hash_checked_before_load(self):
        import torch

        with TemporaryDirectory() as directory:
            path = Path(directory) / "different.so"
            path.write_bytes(b"not the recorded C extension")
            with (
                patch.dict(os.environ, {"HISPARSE_MINIMAX_SM80_MARLIN": "1"}),
                patch.object(torch.ops, "load_library") as load,
            ):
                with self.assertRaisesRegex(ValueError, "recorded C binary"):
                    marlin.load_c_ops(path)
                load.assert_not_called()
