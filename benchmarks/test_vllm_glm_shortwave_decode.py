from enum import Enum, auto
from itertools import count
import json
from types import SimpleNamespace

import pytest

from benchmarks import vllm_glm_shortwave_decode as decode


class OutputKind(Enum):
    FINAL_ONLY = auto()
    CUMULATIVE = auto()


class FakeEngine:
    def __init__(self, *, split_ordinal=None):
        self.requests = []
        self.ordinal = 0
        self.waited = False
        self.split_ordinal = split_ordinal

    def has_unfinished_requests(self):
        return bool(self.requests) and self.ordinal < 160

    def add_request(self, request_id, prompt, sampling):
        assert sampling.output_kind == OutputKind.CUMULATIVE
        self.requests.append((request_id, prompt))

    def step(self):
        if self.ordinal == 50 and not self.waited:
            self.waited = True
            return []
        self.ordinal += 1
        requests = self.requests[:-1] if self.ordinal == self.split_ordinal else self.requests
        return [
            SimpleNamespace(
                request_id=request_id,
                outputs=[SimpleNamespace(token_ids=[request_id] * self.ordinal)],
                finished=self.ordinal == 160,
            )
            for request_id, _ in reversed(requests)
        ]


def test_shortwave_uses_full_output_steps_and_returns_input_order(monkeypatch, tmp_path):
    monkeypatch.setattr(decode, "perf_counter_ns", count(step=1_000_000).__next__)
    llm = SimpleNamespace(llm_engine=FakeEngine(), request_counter=count(9))
    params = SimpleNamespace(n=1, max_tokens=160, output_kind=OutputKind.FINAL_ONLY)
    final = decode.run_decode(llm, [[90], [91], [92], [93]], params, tmp_path)
    assert [output.request_id for output in final] == ["9", "10", "11", "12"]
    assert all(output.finished and len(output.outputs[0].token_ids) == 160 for output in final)
    assert params.output_kind == OutputKind.FINAL_ONLY
    receipt = json.loads((tmp_path / "shortwave-decode-timing.json").read_text())
    assert receipt["intervals"] == 96
    assert receipt["window_seconds"] == 0.097
    assert receipt["decode_tokens_s"] == pytest.approx(384 / 0.097)
    assert receipt["step_p50_ms"] == receipt["step_p95_ms"] == 1


def test_shortwave_rejects_split_output_step(tmp_path):
    llm = SimpleNamespace(llm_engine=FakeEngine(split_ordinal=70), request_counter=count())
    params = SimpleNamespace(n=1, max_tokens=160, output_kind=OutputKind.FINAL_ONLY)
    with pytest.raises(ValueError, match="split or skewed"):
        decode.run_decode(llm, [[1], [2], [3], [4]], params, tmp_path)
    assert list(tmp_path.iterdir()) == []
