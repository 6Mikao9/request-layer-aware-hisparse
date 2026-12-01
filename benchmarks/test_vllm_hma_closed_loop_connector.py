"""Exercise the closed-loop release policy without importing a CUDA vLLM build."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class StubReceiver:
    def __init__(self):
        self.ready, self.failed = set(), set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if num_computed_tokens or request.prompt_token_ids[-1] != 7:
            raise ValueError("external capture mismatch")
        return len(request.prompt_token_ids) - 1, True


def connector():
    def results():
        return SimpleNamespace(finished_recving=set(), failed_recving=set())
    deps = {
        "benchmarks.vllm_hma_wave_connector": SimpleNamespace(
            KVConnectorTransferResults=results, MiniMaxSSDWaveConnector=StubReceiver),
        "benchmarks.vllm_hma_producer": SimpleNamespace(ids_hash=tuple),
    }
    spec = importlib.util.spec_from_file_location("isolated_connector",
        Path(__file__).with_name("vllm_hma_closed_loop_connector.py"))
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(mod)
    return mod.MiniMaxSSDWaveConnector()


class ReleaseTests(unittest.TestCase):
    def test_partial_ready_then_new_request_and_later_failure(self):
        c = connector()
        self.assertFalse(c.get_transfer_results(set()).finished_recving)
        c.ready.add("r0")
        self.assertEqual(c.get_transfer_results(set()).finished_recving, {"r0"})
        c.ready.update(("r1", "r2"))
        self.assertEqual(c.get_transfer_results({"r0"}).finished_recving, {"r1", "r2"})
        c.failed.update(("r0","r1","r2","r3"))
        self.assertEqual(c.get_transfer_results(set()).failed_recving, {"r3"})
        self.assertFalse(c.get_transfer_results(set()).failed_recving)

    def test_independent_input_and_p_boundary(self):
        c = connector()
        def req(rid, ids):
            return SimpleNamespace(request_id=rid, prompt_token_ids=ids)
        c.get_num_new_matched_tokens(req("a", [1, 7]), 0)
        c.get_num_new_matched_tokens(req("a", [1, 7]), 0)
        with self.assertRaises(ValueError):
            c.get_num_new_matched_tokens(req("b", [1, 7]), 0)
        with self.assertRaises(ValueError):
            c.get_num_new_matched_tokens(req("b", [2, 8]), 0)
        self.assertEqual(c.get_num_new_matched_tokens(req("b", [2, 7]), 0), (1, True))
