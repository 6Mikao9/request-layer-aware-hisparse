import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.minimax_overlap import verify
from runtime.launch import check_elastic_execution


class OverlapEvidenceTests(unittest.TestCase):
    def test_overlap_allowed_for_pd_decode_only(self):
        opts = ["--disable-radix-cache","--cuda-graph-config",
                '{"prefill":{"backend":"disabled"},"decode":{"backend":"full","bs":[8]}}']
        with self.assertRaises(ValueError):
            check_elastic_execution(opts,"minimax_m3")
        for model in ("minimax_m3","dsa","deepseek_v4"):
            check_elastic_execution(opts+["--disaggregation-mode","decode"],model)
            with self.assertRaises(ValueError):
                check_elastic_execution(opts+["--disaggregation-mode","decode","--enable-two-batch-overlap"],model)

    def test_all_ranks_graph_membership_and_overlap(self):
        entries=[dict(rid=str(i),length=8000+i,first=i,sha=f"manifest-{i}") for i in range(8)]
        tags=[hashlib.sha256(e["rid"].encode()).hexdigest()[:20] for e in entries]
        with TemporaryDirectory() as td:
            root=Path(td)
            for rank in range(8):
                rows=[dict(rank=rank,wave=0,decode_ordinal=step,raw_B=8,rid_tags=tags,
                           seq_lens=[e["length"]+step for e in entries],branch="full_graph_replay_returned",
                           capture_bucket=8) for step in range(1,9)]
                record=dict(native_pd_overlap=True,distinct_streams=True,eligible_steps=8,rows=rows)
                (root/f"overlap-rank-{rank}.json").write_text(json.dumps(record))
                for e in entries:
                    dest=root/e["rid"]
                    dest.mkdir(exist_ok=True)
                    receipt=dict(rank=rank,manifest=e["sha"],rid_sha256=hashlib.sha256(e["rid"].encode()).hexdigest(),
                                 rows=e["length"],readback_layers=60,first_token=e["first"])
                    (dest/f"import-rank-{rank}.json").write_text(json.dumps(receipt))
            self.assertEqual(verify(root,entries)["actual_graph_replay"]["returned_replays"],64)
            path=root/"overlap-rank-7.json"
            for field,value in [("native_pd_overlap",False),("eligible_steps",7)]:
                path.write_text(json.dumps(record | {field:value}))
                with self.assertRaises(ValueError):
                    verify(root,entries)
            record["rows"][-1]["branch"]="eager_fallback"
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                verify(root,entries)
