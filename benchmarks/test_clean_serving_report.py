import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.clean_serving_report import compare


class ReportTest(unittest.TestCase):
    def test_pairs_samples_and_absent_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = []
            for i in range(2):
                d = root/str(i)
                d.mkdir()
                paths = (d/"serving.json",d/"gpu.csv",d/"server.log")
                plan = dict(ttft_slo=2,tpot_slo=1,gpu_budget="80GiB",host_budget=str(i),workload_sha256="abc")
                rows = [dict(id="r",finish="stop",tokens=2,end_s=1,ttft_s=.1,tpot_s=.1+i*.02),
                        dict(id="f",finish="failed",tokens=0,end_s=1,ttft_s=None,tpot_s=None)]
                paths[0].write_text(json.dumps(dict(plan=plan,launch={"diagnostic":False},records=rows)))
                if not i:
                    paths[1].write_text("index,memory.used [MiB]\n0,24 MiB\n0,35 MiB\n")
                paths[2].write_text(["Running: 6 reqs\nRunning: 2 reqs", "#running-req: 12,"][i])
                arms.append(paths)
            result = compare(*arms,expected=1,left_rank_gpus=[0])
            self.assertEqual(result["left"]["gpu_index_peak_used_mib"],{0:35})
            self.assertEqual(result["left"]["rank_peak_used_mib"],{0:35})
            self.assertEqual(result["right"]["sampled_peak_running"],12)
            self.assertIn("incomplete GPU index coverage",result["right"]["evidence_gaps"])
            self.assertAlmostEqual(result["paired_right_minus_left_tpot_ms"]["p50"],20)
            self.assertEqual(result["left"]["natural_stop_fraction"],.5)
            self.assertIn("missing or unequal host_budget declaration",result["comparison_gaps"])
