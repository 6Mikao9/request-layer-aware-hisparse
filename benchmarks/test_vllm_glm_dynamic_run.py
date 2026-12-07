from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import vllm_glm_dynamic_run as run
from runtime import vllm_glm_dynamic_manifest as dm
from runtime.test_vllm_glm_dynamic_manifest import checkpoint

PLANNING = dict(gpu_kv_bytes_per_rank=22764257280, host_pool_gib=112, concurrency=9)
BASE = ["vllm", "serve", "/model", "--attention-config", '{"hisparse_config": {"device_buffer_size": 4096}}']


def manifest():
    return dm.parse(dm.canonical(dm.build(checkpoint(), planning=PLANNING)))


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def passing_run(root, m, plan):
    """Receipts of a run that forced S0 -> S12 -> S0 on eight ranks."""
    steps = plan["steps"]
    capture = dict(event="glm_dynamic_graph_capture", buckets=[1, 2, 4, 8, 9],
                   routes={str(t): {"direct": 78 - s, **({"native": s} if s else {})} for t, s in enumerate(m.tiers)})
    scheduler = [dict(event="glm_dynamic_layout", profiling=False, gpu_blocks=308760, stride_bytes=73728),
                 dict(event="glm_dynamic_engine_runtime", async_scheduling=True)]
    for epoch, step in enumerate(steps, 1):
        up = step["direction"] == "up"
        scheduler.append(dict(event="glm_dynamic_transition", action="commit", proposal_epoch=epoch,
                              from_tier=0 if up else 1, target_tier=step["tier"], reason="forced_plan",
                              forced_at_step=step["at_step"], reclaimed_blocks=96 if up else 0,
                              hostcopy_pages=0, restore_pages=0 if up else 96, elapsed_from_proposal_ms=3.0,
                              scheduler_step=step["at_step"]))
    for kind, frm, to in (("up", 0, 1), ("down", 1, 0)):
        scheduler.append(dict(event="glm_dynamic_transition", action="commit", proposal_epoch=len(steps) + 1
                              + (kind == "down"), from_tier=frm, target_tier=to, reason="pressure",
                              forced_at_step=None, reclaimed_blocks=12, hostcopy_pages=0,
                              restore_pages=12 * (kind == "down"), elapsed_from_proposal_ms=1.0, scheduler_step=900))
    write_lines(root / "scheduler.jsonl", scheduler)
    commits = [r for r in scheduler if r["event"] == "glm_dynamic_transition"]
    for rank in range(8):
        rows = [capture]
        for commit in commits:
            rows.append(dict(event="glm_dynamic_route", epoch=commit["proposal_epoch"], tier=commit["target_tier"]))
            rows.append(dict(event="glm_dynamic_restore", ok=True, bytes=7077888))
            rows.append(dict(event="glm_dynamic_graph_replays", epoch=commit["proposal_epoch"],
                             tier=commit["target_tier"], replays={"9": 40}))
        write_lines(root / f"worker-rank-{rank}.jsonl", rows)
    write_lines(root / "install-1.jsonl", [dict(event="glm_dynamic_install", manifest_digest=m.digest)])
    (root / "reference-check.json").write_text(json.dumps([dict(exact_match=True, first_differing_ordinal=None)] * 9))


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.m = manifest()
        self.plan = dm.force_plan(self.m, [1, 0], start_step=64, interval=64)

    def test_dynamic_argv_turns_on_async_and_freezes_the_kv_budget(self):
        argv = run.dynamic_argv(BASE, self.m)
        self.assertIn("--async-scheduling", argv)
        self.assertEqual(argv[argv.index("--kv-cache-memory-bytes") + 1], "22764257280")
        self.assertEqual(argv[argv.index("--block-size") + 1], "64")
        self.assertEqual(argv[argv.index("--tensor-parallel-size") + 1], "8")
        for bad in (BASE + ["--enforce-eager"], BASE + ["--no-async-scheduling"],
                    BASE + ["--kv-cache-memory-bytes", "1"], BASE + ["--kv-cache-dtype", "fp8"], BASE[:3]):
            with self.assertRaises(ValueError):
                run.dynamic_argv(bad, self.m)
        with self.assertRaises(ValueError):
            run.dynamic_argv(BASE, dm.parse(dm.canonical(dm.build(checkpoint()))))

    def test_launch_env_pins_files_and_clears_other_placements(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, plan = Path(tmp) / "m.json", Path(tmp) / "p.json"
            dm.write_new(path, self.m.data)
            dm.write_new(plan, self.plan)
            env = run.launch_env(path, tmp, force_plan=plan,
                                 base={"VLLM_GLM_LAYER_CONFIG": "x", "VLLM_GLM_SIDESTREAM": "2", "PYTHONPATH": "/p"})
            self.assertEqual(env[dm.SHA_ENV], dm.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(env[dm.PLAN_SHA_ENV], dm.sha256(plan.read_bytes()).hexdigest())
            self.assertEqual((env["VLLM_HMA_VERIFIED_RESIDENT_BACKING"],
                              env["VLLM_HMA_PUBLISH_BACKING_AT_DECODE_BOUNDARY"]), ("1", "1"))
            self.assertNotIn("VLLM_GLM_LAYER_CONFIG", env)
            self.assertNotIn("VLLM_GLM_SIDESTREAM", env)
            self.assertTrue(env["PYTHONPATH"].startswith(str(run.REPO / "benchmarks" / "vllm_pd_probe")))
            self.assertTrue(env["PYTHONPATH"].endswith("/p"))

    def test_source_identity_reports_each_mismatched_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = root / "v1" / "engine" / "core.py"
            good.parent.mkdir(parents=True)
            good.write_bytes(b"pinned")
            pinned = {"vllm.v1.engine.core": dm.sha256(b"pinned").hexdigest(), "vllm.v1.core.absent": "0" * 64}
            with patch.object(run, "pins", return_value=pinned):
                result = run.source_identity(root)
            self.assertEqual(result["status"], "fail")
            self.assertEqual(list(result["mismatched"]), ["vllm.v1.core.absent"])
            self.assertEqual(set(run.pins()) >= {"vllm.v1.engine.core", "vllm.v1.worker.gpu.cudagraph_utils"}, True)

    def test_sealed_p_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "p0"
            for rank in range(8):
                (root / f"rank-{rank}").mkdir(parents=True)
                (root / f"rank-{rank}" / "receipt.json").write_text("{}")
            (root / "job.json").write_text(json.dumps(dict(tp=8, checkpoint_sha256="w")))
            (root / "complete.json").write_text(json.dumps(dict(tp=8)))
            (root / "ref.json").write_text("{}")
            cohort = Path(tmp) / "cohort.json"
            cohort.write_text(json.dumps([dict(capture=str(root), reference=str(root / "ref.json"))]))
            self.assertEqual(run.sealed_p(cohort, tp=8, weights_sha256="w")["status"], "pass")
            result = run.sealed_p(cohort, tp=8, weights_sha256="other")
            self.assertEqual(result["status"], "fail")
            (root / "rank-7" / "receipt.json").unlink()
            self.assertIn("[7]", run.sealed_p(cohort, tp=8, weights_sha256="w")["problems"][0])

    def test_verify_passes_a_complete_closed_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            passing_run(Path(tmp), self.m, self.plan)
            verdict = run.verify_run(tmp, self.m, tp=8, plan=self.plan)
            self.assertEqual(verdict["status"], "pass", verdict["first_failure"])
            statuses = {c["name"]: c["status"] for c in verdict["checks"]}
            self.assertEqual(statuses["natural_pressure"], "pass")
            self.assertEqual(statuses["forced_plan"], "pass")
            self.assertEqual([t["to_tier"] for t in verdict["transitions"]], [1, 0, 1, 0])

    def test_verify_names_the_first_failure(self):
        cases = {
            "route_agreement": lambda root: write_lines(root / "worker-rank-5.jsonl",
                                                        run.read_jsonl(root / "worker-rank-5.jsonl")[:1]),
            "async_scheduling": lambda root: write_lines(root / "scheduler.jsonl", [
                dict(r, async_scheduling=False) if r["event"] == "glm_dynamic_engine_runtime" else r
                for r in run.read_jsonl(root / "scheduler.jsonl")]),
            "graph_buckets": lambda root: write_lines(root / "worker-rank-2.jsonl", run.read_jsonl(
                root / "worker-rank-2.jsonl") + [dict(event="glm_dynamic_graph_miss", epoch=1, tier=1, num_tokens=7)]),
            "tokens": lambda root: (root / "reference-check.json").write_text(json.dumps(
                [dict(exact_match=False, first_differing_ordinal=33)])),
            "graph_capture": lambda root: write_lines(root / "worker-rank-0.jsonl", [dict(
                event="glm_dynamic_graph_capture", routes={"1": {"direct": 78}})] + run.read_jsonl(
                root / "worker-rank-0.jsonl")[1:]),
        }
        for name, damage in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                passing_run(root, self.m, self.plan)
                damage(root)
                verdict = run.verify_run(root, self.m, tp=8, plan=self.plan)
                self.assertEqual(verdict["status"], "fail")
                self.assertEqual({c["name"]: c["status"] for c in verdict["checks"]}[name], "fail")
        with tempfile.TemporaryDirectory() as tmp:
            passing_run(Path(tmp), self.m, self.plan)
            other = dm.force_plan(self.m, [1, 0, 1], start_step=64, interval=64)
            verdict = run.verify_run(tmp, self.m, tp=8, plan=other)
            self.assertEqual(verdict["first_failure"]["check"], "forced_plan")

    def test_summary_marks_clean_performance_only_for_formal_verified_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c9-dynamic"
            root.mkdir()
            passing_run(root, self.m, self.plan)
            dm.write_new(root / "closed-loop.json", run.verify_run(root, self.m, tp=8, plan=self.plan))
            (root / "complete.json").write_text(json.dumps(dict(mode="clean", timing=dict(
                client_decode_tokens_s=410.0, client_wave_tpot_ms=21.9,
                client_cadence=dict(per_request_tpot_p50_ms=21.8, per_request_tpot_p95_ms=23.0)))))
            summary = run.summarize([root], self.m)
            self.assertEqual(summary["status"]["real_machine_correctness"], "pass")
            self.assertEqual(summary["status"]["clean_performance"], "not_run")
            self.assertEqual(summary["runs"][0]["request_tpot_p95_ms"], 23.0)
            self.assertEqual(set(summary["runs"][0]), {"run", "mode", "verdict", "decode_tokens_s", "wave_tpot_ms",
                                                       "request_tpot_p50_ms", "request_tpot_p95_ms", "transitions"})

    def test_switch_evidence_flags_switches_that_ran_while_disabled(self):
        captures = {0: [dict(routes={str(t): {"direct": 78 - s, "prefetched": s} for t, s in enumerate(self.m.tiers)})]}
        scheduler = [dict(event="glm_dynamic_decode_page_fence")]
        result = run.switch_activity(self.m, scheduler, captures)
        self.assertEqual(result["status"], "not_run")
        self.assertIn("cross_layer_prefetch", result["observed"])
        self.assertIn("sealed_decode_backup_pages", result["unobserved"])
        off = dm.parse(dm.canonical(dm.build(checkpoint(), planning=PLANNING,
                                             switches=dict(cross_layer_prefetch=False))))
        self.assertEqual(run.switch_activity(off, scheduler, captures)["contradicted"], ["cross_layer_prefetch"])

    def test_same_s_fixed_control_reuses_the_tier_mask(self):
        fixed = run.fixed_placement(self.m, 5)
        self.assertEqual(fixed["offload_layers"], sorted(self.m.offloaded(5)))
        self.assertEqual((fixed["family"], fixed["layer_count"]), ("glm53", 78))
        for tier in (0, 9):
            with self.assertRaises(ValueError):
                run.fixed_placement(self.m, tier)

    def test_cli_plan_env_and_argv(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as out:
            root = Path(tmp)
            dm.write_new(root / "m.json", self.m.data)
            (root / "base.json").write_text(json.dumps(BASE))
            self.assertEqual(run.main(["plan", "--manifest", str(root / "m.json"), "--out", str(root / "p.json")]), 0)
            plan = json.loads((root / "p.json").read_text())
            self.assertEqual([s["tier"] for s in plan["steps"]], list(run.CLOSED_LOOP_TIERS))
            run.main(["env", "--manifest", str(root / "m.json"), "--receipts", tmp, "--force-plan", str(root / "p.json")])
            self.assertIn(dm.PLAN_SHA_ENV, out.getvalue())
            run.main(["argv", "--manifest", str(root / "m.json"), "--base", str(root / "base.json"),
                      "--out", str(root / "argv.json")])
            self.assertIn("--async-scheduling", json.loads((root / "argv.json").read_text()))


if __name__ == "__main__":
    unittest.main()
