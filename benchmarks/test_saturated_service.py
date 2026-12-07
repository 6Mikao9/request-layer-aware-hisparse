import unittest
from benchmarks.saturated_service import summarize, send
from unittest.mock import patch
from io import BytesIO


class SaturationTests(unittest.TestCase):
    def test_usage_counts_tokens_in_coalesced_event(self):
        sse = b'data: {"choices":[{"text":"abc","finish_reason":"stop"}]}\n' + \
              b'data: {"usage":{"completion_tokens":7},"choices":[]}\ndata: [DONE]\n'
        with patch("benchmarks.saturated_service.urlopen", return_value=BytesIO(sse)):
            r = send("http://local","m",("request",0,[1]),10,0,4)
        self.assertEqual((r["tokens"],r["finish"]), (7,"stop"))

    def test_offer_denominator_and_missing_timing(self):
        base=dict(end_s=4,tokens=3,ttft_s=1,tpot_s=.1)
        rows=[dict(base,finish=f) for f in ("stop","length","failed")]
        rows.append(dict(base,finish="stop",tokens=1,tpot_s=None))
        score=summarize(rows,2,.2)
        self.assertEqual((score["offered"],score["compliant"],score["tokens_per_s"]), (4,1,7/4))
        self.assertEqual(score["latency"]["tpot_s"]["n"],2)

    def test_replay_uses_all_measured_rows_after_separate_warmup(self):
        import hashlib
        import json
        import tempfile
        from pathlib import Path
        from benchmarks.saturated_service import main

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = b'{"input_ids":[1]}\n' * 5
            (root/"agent").write_bytes(raw)
            (root/"launch").write_text(json.dumps(dict(diagnostic=False, requested_batch=1,
                workload_sha256=hashlib.sha256(raw).hexdigest())))
            argv = ["run","--workload",str(root/"agent"),"--launch",str(root/"launch"),
                    "--out",str(root/"report"),"--url","http://local","--model","m",
                    "--gpu-budget","80GiB","--host-budget","8GiB","--rate","1000","--workers","2",
                    "--warmup","1","--max-tokens","4","--ttft-slo","2","--tpot-slo","1"]
            response = b'data: {"choices":[{"text":"a","finish_reason":"stop"}],"usage":{"completion_tokens":2}}\n'
            with patch("sys.argv", ["bench",*argv]), patch("benchmarks.saturated_service.urlopen",
                       side_effect=lambda *args, **kwargs: BytesIO(response)) as transport:
                main()
            report = json.loads((root/"report").read_bytes())
            self.assertEqual(transport.call_count,5)
            self.assertEqual(report["summary"]["offered"],4)
            self.assertEqual([(r["id"],r["due_s"]) for r in report["records"]],
                             [(f"req-{i}",i/1000) for i in range(4)])
