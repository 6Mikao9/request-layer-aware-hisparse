"""CPU unit tests for vLLM MiniMax teacher-forcing logits and Top-K parity."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmarks.vllm_minimax_teacher_parity import (
    build_plan_and_merge,
    canonical_prefix_sha256,
    qualify_arms,
    resolve_attention_consumed,
)


class MiniMaxTeacherParityTest(unittest.TestCase):
    def _tables(self):
        # 2 requests, seq_lens 260 (3 visible blocks: 0, 1, 2) and 130 (2 visible blocks: 0, 1).
        # Req 0: block 0 resident (gpu 5), block 1 hot (gpu 11 <- host 101), block 2 resident (gpu 7).
        # Req 1: block 0 hot (gpu 12 <- host 202), block 1 resident (gpu 9).
        stride = 128
        num_blocks = 32
        owners = np.array([0, 1], dtype=np.int32)
        seq_lens = np.array([260, 130], dtype=np.int32)
        source_table = np.array(
            [
                [100, 101, 102, 0],
                [200, 201, 0, 0],
            ],
            dtype=np.int32,
        )
        # Note: req 1 block 0 host_block is 200.
        resident_table = np.array(
            [
                [5, 0, 7, 0],
                [0, 9, 0, 0],
            ],
            dtype=np.int32,
        )
        hot_block_table = np.array(
            [
                [0, 11, 0, 0],
                [12, 0, 0, 0],
            ],
            dtype=np.int32,
        )
        state_indices = np.array([1, 0], dtype=np.int32)
        dgi = np.full((2, 4), -1, dtype=np.int32)
        dgi[1, 1] = 101 * 128  # owner 0, slot 1 -> host block 101 -> logical block 1
        dgi[0, 0] = 200 * 128  # owner 1, slot 0 -> host block 200 -> logical block 0
        return dict(
            owners=owners,
            seq_lens=seq_lens,
            source_table=source_table,
            resident_table=resident_table,
            hot_block_table=hot_block_table,
            state_indices=state_indices,
            device_global_indices=dgi,
            attention_block_stride=stride,
            num_blocks=num_blocks,
            logical_block_size=128,
        )

    def test_resolve_attention_consumed_mixed_resident_and_hot(self):
        t = self._tables()
        phys = np.array(
            [[[5 * 128, 11 * 128, 7 * 128, -1], [12 * 128, 9 * 128, -1, -1]]],
            dtype=np.int32,
        )
        logical, counts = resolve_attention_consumed(physical_topk=phys, **t)
        self.assertEqual(logical, [[[0, 1, 2, -1], [0, 1, -1, -1]]])
        self.assertEqual(counts, {"resident_consumed": 3, "hot_consumed": 2, "padding_consumed": 3})

    def test_resolve_attention_consumed_rejects_corrupt_mappings(self):
        t = self._tables()
        # Unmapped physical block 15
        bad_phys = np.array([[[15 * 128, -1], [9 * 128, -1]]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "unmapped physical block"):
            resolve_attention_consumed(physical_topk=bad_phys, **t)

        # Misaligned physical stride
        bad_stride = np.array([[[5 * 128 + 3, -1], [9 * 128, -1]]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "invalid attention physical address"):
            resolve_attention_consumed(physical_topk=bad_stride, **t)

        # Missing hot key (-1) on consumed hot block
        t_missing_key = self._tables()
        t_missing_key["device_global_indices"][1, 1] = -1
        phys = np.array([[[11 * 128, -1], [9 * 128, -1]]], dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "unmapped or unaligned hot key"):
            resolve_attention_consumed(physical_topk=phys, **t_missing_key)

        # Aliased resident and hot physical block
        t_alias = self._tables()
        t_alias["hot_block_table"][0, 2] = 5
        with self.assertRaisesRegex(ValueError, "both resident and hot"):
            resolve_attention_consumed(physical_topk=phys, **t_alias)

    def test_end_to_end_merge_and_qualify_with_sharded_logits(self):
        tp = 4
        vocab_size = 16
        shard_len = 4
        layers = 3
        steps = 2
        prompt = [10, 20, 30]
        req_sha = canonical_prefix_sha256(prompt)
        boundary = 40
        next_tokens = [41, 42]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir = root / "ref"
            cand_dir = root / "cand"
            ref_dir.mkdir()
            cand_dir.mkdir()

            def write_arm(arm_dir: Path, mode: str, *, perturb_logit: bool = False, perturb_consumed: bool = False):
                for r in range(tp):
                    summary_steps = []
                    with (
                        (arm_dir / f"rank-{r}-logits.jsonl").open("w", encoding="utf-8") as lf,
                        (arm_dir / f"rank-{r}-topk.jsonl").open("w", encoding="utf-8") as tf,
                    ):
                        plan_rows = []
                        for step in range(steps):
                            consumed = prompt + [boundary] + next_tokens[:step]
                            psha = canonical_prefix_sha256(consumed)
                            plan_rows.append(
                                {
                                    "sample": "s0",
                                    "request": req_sha,
                                    "step": step,
                                    "prefix_sha256": psha,
                                    "visible_tokens": len(consumed),
                                }
                            )
                            scores = [float(r * 10 + j + step) for j in range(shard_len)]
                            if perturb_logit and r == 2 and step == 1:
                                scores[0] += 0.05
                            lf.write(
                                json.dumps(
                                    {
                                        "sample": "s0",
                                        "request": req_sha,
                                        "step": step,
                                        "prefix_sha256": psha,
                                        "rank": r,
                                        "vocab_start": r * shard_len,
                                        "scores": scores,
                                    }
                                )
                                + "\n"
                            )
                            for lid in range(layers):
                                sel_ids = [0, -1, -1, -1]
                                con_ids = [0, -1, -1, -1]
                                if perturb_consumed and r == 1 and lid == 2 and step == 1:
                                    # Keep index_selected identical, diverge only attention_consumed!
                                    con_ids = [-1, -1, -1, -1]
                                for stage_name, ids_out in (
                                    ("index_selected", sel_ids),
                                    ("attention_consumed", con_ids),
                                ):
                                    tf.write(
                                        json.dumps(
                                            {
                                                "sample": "s0",
                                                "request": req_sha,
                                                "step": step,
                                                "prefix_sha256": psha,
                                                "stage": stage_name,
                                                "layer": lid,
                                                "rank": r,
                                                "local_head": 0,
                                                "global_head": r,
                                                "logical_ids": ids_out,
                                            }
                                        )
                                        + "\n"
                                    )
                            summary_steps.append(
                                {
                                    "step": step,
                                    "mode": "graph" if step > 0 else "eager",
                                    "nd": 1,
                                    "resident_consumed": 0 if mode == "force" else layers,
                                    "hot_consumed": layers if mode == "force" else 0,
                                    "min_distinct_layer_selections": 1,
                                    "max_distinct_layer_selections": 1,
                                }
                            )
                    summary = {
                        "rank": r,
                        "mode": mode,
                        "steps": steps,
                        "tp": tp,
                        "vocab_size": vocab_size,
                        "vocab_start": r * shard_len,
                        "shard_len": shard_len,
                        "summary_steps": summary_steps,
                    }
                    if mode == "record":
                        summary["recorded_tokens"] = {req_sha: next_tokens}
                        summary["plan_rows"] = plan_rows
                    (arm_dir / f"rank-{r}-summary.json").write_text(json.dumps(summary), encoding="utf-8")

            write_arm(ref_dir, "record")
            info = build_plan_and_merge(ref_dir, tp=tp, vocab_size=vocab_size, expected_layers=layers, write_plan=True)
            plan_path = Path(info["plan_path"])

            # Patch stage width=4 in plan for this small synthetic test
            plan_obj = json.loads(plan_path.read_bytes())
            for st in plan_obj["stages"].values():
                st["width"] = 4
            plan_path.write_text(json.dumps(plan_obj), encoding="utf-8")

            write_arm(cand_dir, "force")
            res = qualify_arms(plan_path, ref_dir, cand_dir, tp=tp, vocab_size=vocab_size, expected_layers=layers)
            self.assertTrue(res["passes_teacher_parity"])
            self.assertTrue(res["passes_bitwise_parity"])
            self.assertEqual(res["candidate_telemetry"]["hot_consumed_total"], tp * steps * layers)

            # Corrupt one logit > 1e-3
            cand_bad_logit = root / "cand_bad_logit"
            cand_bad_logit.mkdir()
            write_arm(cand_bad_logit, "force", perturb_logit=True)
            res_bad_logit = qualify_arms(
                plan_path, ref_dir, cand_bad_logit, tp=tp, vocab_size=vocab_size, expected_layers=layers
            )
            self.assertFalse(res_bad_logit["passes_teacher_parity"])

            # Corrupt only attention_consumed while index_selected matches
            cand_bad_attn = root / "cand_bad_attn"
            cand_bad_attn.mkdir()
            write_arm(cand_bad_attn, "force", perturb_consumed=True)
            res_bad_attn = qualify_arms(
                plan_path, ref_dir, cand_bad_attn, tp=tp, vocab_size=vocab_size, expected_layers=layers
            )
            self.assertFalse(res_bad_attn["passes_teacher_parity"])
            self.assertTrue(res_bad_attn["tolerance_gate"]["logits"]["passes_logit_gate"])
            self.assertFalse(res_bad_attn["tolerance_gate"]["topk"]["passes_topk_gate"])


if __name__ == "__main__":
    unittest.main()
