"""CPU checks for the SM80 native GLM adapter's artifact and evidence gates."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from benchmarks.glm51_sm80_gate import gate
from runtime.compat import glm51_sm80 as port


class AdapterTest(unittest.TestCase):
    def test_prepared_source_matches_vendored_port(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "kernels"
            port.prepare(dest)
            manifest = json.loads((dest / "manifest.json").read_bytes())
            self.assertEqual(manifest["original"], port.PINS)
            for name, source in port.sources().items():
                self.assertEqual(source, (dest / (name + ".py")).read_bytes())
                self.assertEqual(port.digest(source), manifest["ported"][name])
                self.assertNotIn(b"from vllm", source)

    def test_only_successful_captured_dispatch_counts(self):
        mock = Mock()
        cuda = mock.cuda.is_current_stream_capturing
        fn = Mock()
        with patch.dict(port.CAPTURED, paged_index=False):
            dispatch = port.captured_dispatch("paged_index", fn, mock)
            cuda.return_value = False
            dispatch()
            self.assertFalse(port.CAPTURED["paged_index"])
            cuda.return_value = True
            fn.side_effect = ValueError()
            with self.assertRaises(ValueError):
                dispatch()
            self.assertFalse(port.CAPTURED["paged_index"])
            fn.side_effect = None
            dispatch()
            self.assertTrue(port.CAPTURED["paged_index"])

    def test_native_layout_and_holes_cpu(self):
        self.assertEqual(gate("cpu"), dict(device="cpu", real_triton=False, cuda_graph_replayed=False))
