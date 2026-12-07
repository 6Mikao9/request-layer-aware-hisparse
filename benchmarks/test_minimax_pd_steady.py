"""CPU coverage for the matched MiniMax performance window."""

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from benchmarks import virtual_pd_minimax_b8 as frozen
from benchmarks.minimax_pd_steady import (
    GpuClocks,
    capture_prefill_chunk,
    collect,
    command,
    context_length,
    host_snapshot,
    publish_summary,
    sglang_stream,
    tensor_parallel_size,
    wave_identity,
)
from benchmarks.minimax_steady_window import (
    OUTPUT,
    PLACEMENT_ENV,
    Window,
    install,
    pool_capacity,
)


def test_marlin_flag_preserves_arm_launch_geometry(tmp_path):
    from benchmarks.minimax_resident import MARLIN_FLAG, projection_request

    extension = tmp_path / "extension with spaces.so"
    extension.write_bytes(b"test extension")
    common = ["--model-path", "model", "--tp-size", "8", "--max-running-requests", "1",
              "--decode-log-interval", "1", "--cuda-graph-config", "{}"]
    sparse = ["--enable-hisparse", "--hisparse-config", '{"top_k":2048,"host_to_device_ratio":2}']
    for arm in "ABDE":
        prefix = {
            "A": ["python", "-m", "benchmarks.minimax_resident"],
            "B": ["python", "stock.py"],
            "D": ["python", "-m", "runtime.launch", "--hisparse-elastic-config", "steady",
                  "--sm80-bf16-projections", "--"],
            "E": ["python", "-m", "runtime.launch", "--hisparse-elastic-config", "smooth",
                  "--sm80-bf16-projections", "--"],
        }[arm]
        argv = prefix + common + (sparse if arm != "A" else [])
        base = NS(command=lambda *args: list(argv))
        args = NS(arm=arm, devices="0,1,2,3")
        stock = command(base,args,16)
        args.sm80_marlin_projections = extension
        selected = command(base,args,16)
        assert selected[selected.index(MARLIN_FLAG)+1] == str(extension.resolve())
        assert selected[selected.index("--model-path"):] == stock[stock.index("--model-path"):]
        assert "--sm80-bf16-projections" not in selected
        assert "--max-total-tokens" not in selected and "--disable-overlap-schedule" not in selected
        assert ("--enable-hisparse" in selected) == (arm != "A")
        assert ("benchmarks.minimax_resident" in selected) == (arm == "A")
        assert ("runtime.launch" in selected) == (arm != "A")
    assert projection_request(extension) == dict(
        requested_projection_backend="marlin",
        marlin_extension_sha256=hashlib.sha256(b"test extension").hexdigest(),
    )


def test_native_reference_uses_resident_marlin_request(tmp_path):
    from benchmarks.minimax_pd_steady import native_reference, same_projection_request
    from benchmarks.minimax_resident import MARLIN_FLAG, projection_request

    extension = tmp_path / "projection.so"
    extension.write_bytes(b"reference extension")
    argv = ["python", "-m", "benchmarks.minimax_resident", "--model-path", "model",
            "--tp-size", "4", "--max-running-requests", "1", "--decode-log-interval", "1",
            "--cuda-graph-config", "{}", "--disaggregation-mode", "decode",
            "--disaggregation-transfer-backend", "fake"]
    base = NS(command=lambda *args: list(argv), environment=lambda *args: {},
              save=lambda path,row: path.write_text(json.dumps(row)))
    options = NS(arm="ref", out=tmp_path, devices="0,1,2,3", sglang_python=tmp_path,
                 execute=False, sm80_marlin_projections=extension)
    native_reference(options,base,[{"rid":"r"}],[[1]],"wave")
    plan=json.loads((tmp_path/"plan.json").read_text())
    assert plan["arm"]=="ref" and "benchmarks.minimax_resident" in plan["cmd"]
    assert MARLIN_FLAG in plan["cmd"] and "--disaggregation-mode" not in plan["cmd"]
    assert same_projection_request(plan,projection_request(extension))
    assert not same_projection_request(plan,{})


def test_native_tp8_capture_prefill_chunk_plan_isolated_from_decode(tmp_path):
    from benchmarks.minimax_pd_steady import native_reference

    argv = ["python", "-m", "benchmarks.minimax_resident", "--model-path", "model",
            "--tp-size", "8", "--max-running-requests", "1", "--decode-log-interval", "1",
            "--cuda-graph-config", "{}", "--disaggregation-mode", "decode",
            "--disaggregation-transfer-backend", "fake", "--chunked-prefill-size", "2048",
            "--max-prefill-tokens", "12288"]
    base = NS(command=lambda *args: argv.copy(), environment=lambda *args: {},
              save=lambda path, row: path.write_text(json.dumps(row)))
    common = dict(arm="ref", devices="0,1,2,3,4,5,6,7", execute=False,
                  capture_native_tp8=True, sglang_python=tmp_path)
    for chunk in (None, 8192):
        out = tmp_path / str(chunk)
        out.mkdir()
        native_reference(NS(**common, out=out, capture_prefill_chunk=chunk),
                         base, [{"rid": "r"}], [[1]], "wave")
        plan = json.loads((out / "plan.json").read_text())
        cmd = plan["cmd"]
        assert cmd[cmd.index("--chunked-prefill-size") + 1] == str(chunk or 2048)
        assert cmd[cmd.index("--max-prefill-tokens") + 1] == "12288"
        assert plan.get("capture_prefill_chunk") == chunk
    default_argv = command(base, NS(arm="A", devices=common["devices"]), 1)
    assert default_argv[default_argv.index("--chunked-prefill-size") + 1] == "2048"

    with unittest.TestCase().assertRaisesRegex(ValueError, "exceeds"):
        native_reference(NS(**common, out=tmp_path, capture_prefill_chunk=16384),
                         base, [{"rid": "r"}], [[1]], "wave")


def test_prefill_chunk_override_rejects_invalid_role_topology_and_alignment():
    common = dict(arm="ref", devices="0,1,2,3,4,5,6,7", capture_native_tp8=True,
                  capture_prefill_chunk=8192)
    for invalid, message in (({"arm": "B"}, "requires"), ({"capture_native_tp8": False}, "requires"),
                             ({"devices": "0,1,2,3"}, "requires"),
                             ({"capture_prefill_chunk": 8191}, "multiple"),
                             ({"capture_prefill_chunk": 0}, "multiple")):
        with unittest.TestCase().assertRaisesRegex(ValueError, message):
            capture_prefill_chunk(NS(**(common | invalid)))


class Event:
    def __init__(self):
        self.records = 0
        self.syncs = 0

    def record(self, stream):
        self.records += 1

    def synchronize(self):
        self.syncs += 1

    def elapsed_time(self, other):
        return 128.25


class SteadyTests(unittest.TestCase):
    def test_residency_observer_rejects_baselines_before_building_launch(self):
        def forbidden(*args):
            self.fail("invalid baseline configuration reached the launch builder")
        with patch.dict(os.environ, {"MM_STEADY_RESIDENCY": "1"}):
            for arm in ("A", "B"):
                with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, "unset it for A/B"):
                    command(NS(command=forbidden), NS(arm=arm), 16)

    def test_fixed_context_preserves_real_length_and_decode_budget(self):
        self.assertEqual(context_length([10982], 12928), 12928)
        self.assertEqual(context_length([10982, 12191], 12928), 12928)
        self.assertEqual(context_length([10982]), ((10982 + OUTPUT + 255) // 128) * 128)
        for fixed in (12191, 0, True):
            with self.assertRaises(ValueError):
                context_length([12191], fixed)

    def test_tp4_launch_and_reference_cannot_silently_reuse_tp8(self):
        entries = [{"sha": "manifest", "input_sha": "input"}]
        self.assertNotEqual(wave_identity(entries, 4), wave_identity(entries, 8))
        self.assertEqual(tensor_parallel_size(NS(devices="0,1,2,3")), 4)
        for devices in ("0,1,2", "0,1,2,2", "0,1,2,x"):
            with self.assertRaises(ValueError):
                tensor_parallel_size(NS(devices=devices))
        argv = ["--tp-size", "8", "--max-running-requests", "8",
                "--decode-log-interval", "1", "--cuda-graph-config", "{}"]
        base = NS(command=lambda *args: argv.copy())
        cmd = command(base, NS(arm="A", devices="0,1,2,3"), 12)
        self.assertEqual(cmd[cmd.index("--tp-size") + 1], "4")
        self.assertEqual(cmd[cmd.index("--max-running-requests") + 1], "12")
        self.assertEqual(json.loads(cmd[cmd.index("--cuda-graph-config") + 1])["decode"]["bs"], [12])

    def test_reference_suffix_difference_is_performance_only(self):
        def save(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")

        def proof(tokens):
            return {
                "rid": "request",
                "first": tokens[0],
                "count": len(tokens),
                "decode_count": len(tokens) - 1,
                "sha256": hashlib.sha256(
                    json.dumps(tokens[1:], separators=(",", ":")).encode()
                ).hexdigest(),
            }

        reference_ids = [1] * OUTPUT
        observed_ids = reference_ids.copy()
        observed_ids[2] = 2
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            reference = out / "reference"
            reference.mkdir()
            ref = {
                "arm": "ref",
                "identity": "wave",
                "outputs": [proof(reference_ids)],
                "reference_kind": "ordinary_tp8_prompt_generation",
            }
            save(reference / "complete.json", ref)
            save(reference / "private-client-outputs.json", [
                {"meta_info": {"id": "request"}, "output_ids": reference_ids},
            ])
            args = NS(reference=reference, allow_output_differences=False)
            summary = {"identity": "wave", "outputs": [proof(observed_ids)]}
            base = NS(save=save)
            results = [{"output_ids": observed_ids}]
            with self.assertRaisesRegex(ValueError, "greedy output differs"):
                publish_summary(base, args, out, summary, results)
            performance = out / "performance-complete.json"
            self.assertFalse(performance.exists())
            args.allow_output_differences = True
            publish_summary(base, args, out, summary, results)
            report = json.loads(performance.read_bytes())
            self.assertFalse((out / "complete.json").exists())
            self.assertFalse(report["independent_native_reference_verified"])
            check = report["output_consistency"]
            self.assertEqual(check["status"], "suffix_mismatch")
            self.assertEqual(check["matching_requests"], 0)
            self.assertEqual(check["first_differing_output_index"], {"request": 2})
            performance.unlink()

            for field, value in (("identity", "different"), ("first", 2)):
                with self.subTest(field=field):
                    different = ref | {"outputs": [proof(reference_ids)]}
                    if field == "first":
                        different["outputs"][0][field] = value
                    else:
                        different[field] = value
                    save(reference / "complete.json", different)
                    with self.assertRaisesRegex(ValueError, "wave or output proof metadata"):
                        publish_summary(base, args, out, summary, results)
                    self.assertFalse(performance.exists())

    def setUp(self):
        self.ids = ["producer-2", "producer-7", "producer-8"]
        self.events = [Event(), Event()]
        self.window = Window(
            self.ids, 0, 128, self.events, None, iter([10, 128000010]).__next__
        )
        self.reqs = [
            NS(rid=rid, output_ids=[i] * OUTPUT) for i, rid in enumerate(self.ids)
        ]
        self.batch = NS(
            requires_logprobs=False,
            forward_mode=NS(is_decode=lambda: True),
            rids=self.ids,
            reqs=self.reqs,
            batch_size=len(self.ids),
        )

    def dispatch(self, bucket=3):
        self.window.policy(self.batch, False)
        self.window.enter(self.batch)
        self.window.replay(NS(size=bucket), self.batch)
        self.window.leave(NS(can_run_graph=True))

    def test_completed_window_and_cross_rank_checks(self):
        for _ in range(OUTPUT - 1):
            self.dispatch()
        self.assertEqual([e.records for e in self.events], [1, 1])
        self.assertEqual([e.syncs for e in self.events], [0, 0])
        proof = self.window.report({r.rid: r for r in self.reqs})
        self.assertEqual(proof["outputs"][0]["decode_count"], 512)
        self.assertEqual(
            proof["outputs"][0]["sha256"],
            hashlib.sha256(
                json.dumps([0] * 512, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            entries = [
                {"rid": rid, "first": i, "length": 10000 + i, "sha": str(i)}
                for i, rid in enumerate(self.ids)
            ]
            for rank in range(8):
                rows = [
                    {
                        "rank": rank,
                        "event": "ready",
                        "rid": e["rid"],
                        "length": e["length"],
                        "slot": i,
                        "cold": True,
                    }
                    for i, e in enumerate(entries)
                ]
                rows.append({"rank": rank, "event": "release", "rids": self.ids})
                (root / f"wave-rank-{rank}.jsonl").write_text(
                    "\n".join(map(json.dumps, rows))
                )
                for e in entries:
                    directory = root / e["rid"]
                    directory.mkdir(exist_ok=True)
                    receipt = {
                        "rank": rank,
                        "manifest": e["sha"],
                        "rid_sha256": hashlib.sha256(e["rid"].encode()).hexdigest(),
                        "rows": e["length"],
                        "readback_layers": 60,
                        "first_token": e["first"],
                    }
                    (directory / f"import-rank-{rank}.json").write_text(
                        json.dumps(receipt)
                    )
                (root / f"steady-rank-{rank}.json").write_text(
                    json.dumps(
                        dict(
                            proof,
                            rank=rank,
                            gpu_uuid=f"gpu{rank}",
                            profile_range=None,
                            capacity_at_release={},
                            capacity_at_end={},
                        )
                    )
                )
            result = collect(root, entries, 128, "B")
            self.assertEqual(result["host_tokens_per_s"], 3000)
            tp4 = collect(root, entries, 128, "B", tp_size=4)
            self.assertEqual(tp4["tp_size"], 4)
            self.assertEqual(len(tp4["rank_gpu_uuids"]), 4)
            self.assertEqual(tp4["host_tokens_per_s"], result["host_tokens_per_s"])
            with self.assertRaisesRegex(ValueError, "TP capture"):
                collect(root, entries, 128, "B", tp8_capsule="wrong-capsule", tp_size=4)
            (root / "steady-rank-7.json").unlink()
            with self.assertRaises(FileNotFoundError):
                collect(root, entries, 128, "B")

    def test_graph_padding_and_serialization_fail(self):
        with self.assertRaises(ValueError):
            self.window.policy(self.batch, True)
        with self.assertRaises(ValueError):
            self.dispatch(8)

    def test_wrong_forward_batch_fails(self):
        self.window.policy(self.batch, False)
        self.window.enter(self.batch)
        with self.assertRaises(ValueError):
            self.window.replay(NS(size=3), NS())

    def test_variable_graph_and_host_cap(self):
        for arm in "ABDE":
            for batch in (1, 12, 64, 96):
                args = NS(arm=arm)
                stock = [
                    "--max-running-requests",
                    "1",
                    "--decode-log-interval",
                    "1",
                    "--cuda-graph-config",
                    "{}",
                ]
                if arm != "A":
                    stock += [
                        "--enable-hisparse",
                        "--hisparse-config",
                        '{"host_to_device_ratio":4}',
                    ]
                cmd = command(NS(command=lambda *_, stock=stock: stock), args, batch)
                self.assertEqual(
                    json.loads(cmd[cmd.index("--cuda-graph-config") + 1])["decode"][
                        "bs"
                    ],
                    [batch],
                )
                self.assertNotIn("--max-total-tokens", cmd)
                if arm != "A":
                    self.assertNotIn(
                        "host_to_device_ratio",
                        json.loads(cmd[cmd.index("--hisparse-config") + 1]),
                    )

    def test_worker_hooks_follow_real_decode_control_flow(self):
        for profiled, placement in ((False, False), (True, False), (False, True)):
            with self.subTest(profiled=profiled, placement=placement), tempfile.TemporaryDirectory() as temp:
                runtime = NS(kv=NS(mode=[0, 1], layers=[2, 3]), level=1, fill_job=None)

                class Backend:
                    def replay(self, shape_key, static_forward_batch):
                        return "graph"

                class Model:
                    def forward(self, batch):
                        Backend().replay(NS(size=batch.batch_size), batch)
                        return NS(can_run_graph=True)

                stream = NS(device=NS(index=0))
                scheduler = NS(
                    forward_stream=stream,
                    on_idle=lambda: None,
                    is_disable_overlap_for_batch=lambda *a, **kw: False,
                )
                model = NS(ModelRunner=Model)
                cuda = NS(
                    current_device=lambda: 0,
                    current_stream=lambda stream=stream: stream,
                    Event=lambda **kw: Event(),
                    get_device_properties=lambda dev: NS(uuid="GPU-a"),
                )
                profile_calls = []
                capture = NS(
                    last=40,
                    step=lambda ordinal, b, profile_calls=profile_calls: (
                        profile_calls.append((ordinal, b)) or nullcontext()
                    ),
                )
                for r in self.reqs:
                    r.finished = lambda: True
                with (
                    patch.dict(os.environ, {"MM_STEADY_STEPS": "128"}, clear=True),
                    patch.dict(sys.modules, {"torch": NS(cuda=cuda)}),
                    patch(
                        "benchmarks.minimax_steady_window.pool_capacity",
                        return_value={"physical": 4096},
                    ),
                    patch(
                        "benchmarks.pd_nsight_window.CaptureWindow.from_env",
                        return_value=capture,
                    ) as capture_factory,
                    patch("runtime.elastic_device._state", return_value={"runtime": runtime}),
                    patch("benchmarks.minimax_steady_window.resident_import_proof", return_value={}),
                ):
                    if profiled:
                        os.environ["HISPARSE_PD_NSYS_RANGE"] = "35:40"
                    if placement:
                        os.environ.update({PLACEMENT_ENV: "1", "MM_STEADY_ARM": "D"})
                    install(
                        scheduler,
                        self.ids,
                        Path(temp),
                        model,
                        Backend,
                        NS(tp_rank=2, tp_size=8),
                    )
                    for ordinal in range(1, OUTPUT + int(placement)):
                        if placement and ordinal in (1, 51):
                            runtime.kv.mode, runtime.level, runtime.fill_job = [1, 1], 0, None
                        elif placement and ordinal in (2, OUTPUT):
                            runtime.kv.mode, runtime.level = [0, 1], 1
                        elif placement and ordinal == 50:
                            runtime.fill_job = object()
                        scheduler.is_disable_overlap_for_batch(
                            self.batch, last_batch=None
                        )
                        Model().forward(self.batch)
                    self.assertFalse(list(Path(temp).iterdir()))
                    scheduler.on_idle()
                    scheduler.on_idle()
                    receipt = json.loads(
                        (Path(temp) / "steady-rank-2.json").read_bytes()
                    )
                    self.assertEqual(receipt["returned_graphs"], 512 + int(placement))
                    self.assertEqual(
                        receipt["profile_range"], "35:40" if profiled else None
                    )
                    self.assertEqual(capture_factory.call_count, int(profiled))
                    self.assertEqual(len(profile_calls), 512 if profiled else 0)
                    self.assertEqual("transition_trace" in receipt, placement)
                    if placement:
                        self.assertEqual(receipt["import_state"]["offloaded_layers"], [2])
                        self.assertEqual(receipt["transition_trace"]["first_decode"]["offloaded_layers"], [])
                        self.assertEqual([row["ordinal"] for row in receipt["transition_trace"]["committed"]],
                                         [2, 51])
                        self.assertEqual(receipt["fill_changes"], [dict(ordinal=50, fill_pending=True),
                                                                    dict(ordinal=51, fill_pending=False)])
                        self.assertEqual(receipt["transition_trace"]["complete_through"], 512)
                        self.assertEqual(receipt["full_graph_ordinals"], list(range(1, 513)))

    def test_actual_pool_bytes_and_vmm_backing(self):
        import torch

        main = NS(
            k_buffer=[torch.zeros(8, 2, dtype=torch.float16)],
            v_buffer=[torch.zeros(8, 2, dtype=torch.float16)],
        )
        index = NS(size=12, k_buffer=[torch.zeros(14, 1, dtype=torch.float16)])
        pool = NS(
            size=6, index_k_pool=index, index_kv_pool=None, main_pool=main, page_size=2
        )
        host = NS(
            size=14,
            k_buffer=torch.zeros(14, 2, dtype=torch.float16),
            v_buffer=torch.zeros(14, 2, dtype=torch.float16),
        )
        scheduler = NS(
            token_to_kv_pool_allocator=NS(get_kvcache=lambda: pool),
            enable_hisparse=True,
            hisparse_coordinator=NS(mem_pool_host=host),
        )
        proof = pool_capacity(scheduler)
        self.assertEqual(
            (
                proof["main_physical_bytes"],
                proof["index_device_bytes"],
                proof["host_main_bytes"],
                proof["logical_main_payload_bytes"],
                proof["effective_host_ratio"],
            ),
            (64, 28, 112, 96, 2),
        )
        rt = NS(
            memory=NS(handles=[0, 1, 2], layout=NS(chunk=16), used_chunks=2),
            hot=NS(tokens=lambda: 4),
            logical=NS(tokens=lambda: 10),
            level=1,
        )
        proof = pool_capacity(scheduler, {"runtime": rt})
        self.assertEqual(
            (
                proof["main_physical_bytes"],
                proof["main_mapped_bytes"],
                proof["active_logical_rows"],
            ),
            (48, 32, 10),
        )
        # Index virtual capacity is 28 bytes, but only one 16-byte chunk
        # is backed. The free chunk is real allocated HBM, counted once.
        rt.memory.buffers = {
            "k": NS(spec=NS(kind="switchable"), chunks=[0, None]),
            "index_k": NS(spec=NS(kind="always"), chunks=[1, None]),
        }
        rt.memory.free_chunks = 1
        proof = pool_capacity(scheduler, {"runtime": rt, "index_stock_bytes": 28})
        self.assertEqual((proof["main_physical_bytes"], proof["index_device_bytes"],
                          proof["shared_unmapped_physical_bytes"], proof["device_main_and_index_bytes"],
                          proof["index_virtual_capacity_bytes"]), (16, 16, 16, 48, 28))
        rt.memory.free_chunks = 0
        with self.assertRaisesRegex(ValueError, "accounting"):
            pool_capacity(scheduler, {"runtime": rt, "index_stock_bytes": 28})

    def test_sglang_sse_boundary_and_real_coalescing(self):
        from io import BytesIO

        messages = []
        for count in range(1, OUTPUT + 1):
            if count == 40:
                continue
            m = {"id": "req", "prompt_tokens": 9000, "completion_tokens": count}
            if count == OUTPUT:
                m["finish_reason"] = {"type": "length"}
            messages.append(b"data: " + json.dumps({"meta_info": m, "output_ids": [count] if count != 41 else [40, 41]}).encode() + b"\n\n")
        wire = BytesIO(b"".join(messages) + b"data: [DONE]\n\n")
        results, events, metrics = sglang_stream(
            wire, [{"rid": "req", "length": 9000}], 128, iter(range(1000)).__next__
        )
        self.assertEqual(results[0]["output_ids"], list(range(1, OUTPUT + 1)))
        self.assertEqual(events["req"][-1][0], 512)
        self.assertEqual(metrics["measured_coalesced_updates"], 1)
        self.assertIsNone(metrics["wave_tpot_p95_ms"])
        self.assertGreater(metrics["whole_window_tokens_s"], 0)
        self.assertGreater(metrics["per_request_tpot_p95_ms"], 0)

    def test_client_ids_and_finish_match_rank_completion(self):
        from benchmarks.minimax_pd_steady import check_client_outputs, digest
        ids = [7] + [3] * (OUTPUT - 1)
        meta = {"id": "req", "finish_reason": {"type": "length"}}
        results = [{"output_ids": ids, "meta_info": meta}]
        entries = [{"rid": "req", "first": 7}]
        proof = [{"rid": "req", "sha256": digest(json.dumps(ids[1:], separators=(",", ":")).encode())}]
        check_client_outputs(results, entries, proof)
        for reason, last in (("stop", 3), ("length", 4)):
            meta["finish_reason"]["type"] = reason
            ids[-1] = last
            with self.assertRaisesRegex(ValueError, "client output"):
                check_client_outputs(results, entries, proof)

    def test_resident_import_detects_host_only_restore_and_wrong_value(self):
        import torch
        from benchmarks.minimax_steady_window import resident_import_proof
        n = 201
        logical = torch.arange(1, n + 1)[None, :]
        host = logical.flip(1)
        data = torch.arange(n + 2)[:, None].float()
        offset = 6
        def physical():
            gpu = torch.zeros((n + offset + 2, 1))
            gpu[logical + offset] = data[host]
            return gpu
        rows = NS(k=[physical(), physical()], v=[physical(), physical()],
                  host=NS(k_buffer=[data, data], v_buffer=[data, data]))
        kv = NS(torch=torch, device="cpu", mode=[0, 1], layers=[0, 1], rows=rows,
                hot_offset=[offset, offset], c=NS(req_to_host_pool=host,
                req_to_token_pool=NS(req_to_token=logical)))
        requests = [NS(origin_input_ids=range(n), kv=NS(req_pool_idx=0))]
        self.assertEqual(resident_import_proof(kv, requests)["layers"], [1])
        rows.v[1][logical[0, 128] + offset] = 0
        with self.assertRaisesRegex(ValueError, "layer 1"):
            resident_import_proof(kv, requests)

    def test_independent_native_reference_uses_unpatched_prompt_and_all_ids(self):
        from io import BytesIO
        from benchmarks.minimax_pd_steady import native_reference
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = NS(arm="ref", out=root, devices="0,1,2,3,4,5,6,7",
                      sglang_python=root, port=1234, execute=True)
            original = ["--disaggregation-mode", "decode", "--disaggregation-transfer-backend", "fake",
                        "--max-running-requests", "1", "--decode-log-interval", "1", "--cuda-graph-config", "{}"]
            base = NS(command=lambda *a: list(original), service=lambda *a: nullcontext(),
                      environment=lambda *a: {}, save=lambda path, obj: path.write_text(json.dumps(obj)))
            entries = [{"rid": "r", "first": 7, "length": 3}]
            def send(req, timeout):
                body = json.loads(req.data)
                self.assertEqual(body["input_ids"], [[1, 2, 3]])
                self.assertEqual(body["sampling_params"]["max_new_tokens"], 513)
                self.assertNotIn("bootstrap_host", body)
                return BytesIO(json.dumps([{"meta_info": {"finish_reason": {"type": "length"}, "id": "r",
                    "prompt_tokens": 3, "completion_tokens": OUTPUT}, "output_ids": [7] * OUTPUT}]).encode())
            with patch("benchmarks.minimax_pd_steady.urlopen", side_effect=send):
                native_reference(args, base, entries, [[1, 2, 3]], "input")
            plan = json.loads((root / "plan.json").read_bytes())
            self.assertNotIn("--disaggregation-mode", plan["cmd"])
            proof = json.loads((root / "complete.json").read_bytes())
            self.assertEqual(proof["reference_kind"], "ordinary_tp8_prompt_generation")
            self.assertEqual(proof["outputs"][0]["decode_count"], 512)

    def test_explicit_ratio_keeps_automatic_hbm_and_reports_real_host_headroom(self):
        argv = [
            "--max-running-requests",
            "1",
            "--decode-log-interval",
            "1",
            "--cuda-graph-config",
            "{}",
            "--enable-hisparse",
            "--hisparse-config",
            '{"host_to_device_ratio":4}',
        ]
        cmd = command(NS(command=lambda *_: argv), NS(arm="D", host_ratio=6), 96)
        self.assertNotIn("--max-total-tokens", cmd)
        self.assertEqual(
            json.loads(cmd[cmd.index("--hisparse-config") + 1])["host_to_device_ratio"],
            6,
        )
        with tempfile.TemporaryDirectory() as temp:
            proc = Path(temp) / "proc"
            cg = Path(temp) / "cg"
            (proc / "self").mkdir(parents=True)
            cg.mkdir()
            (proc / "meminfo").write_text("MemTotal: 300 kB\nMemAvailable: 200 kB\n")
            (proc / "self/cgroup").write_text("0::/\n")
            (cg / "memory.max").write_text("100000")
            (cg / "memory.current").write_text("19000")
            snapshot = host_snapshot(proc, cg)
            self.assertEqual(snapshot["MemAvailable_bytes"], 204800)
            self.assertEqual(snapshot["visible_cgroup_v2"][0]["limit_bytes"], 100000)

    def test_clock_sampling_is_scoped_to_common_window(self):
        monitor = GpuClocks("0,1")
        monitor.samples = [
            (9, "0", "GPU-a", 210, 400),
            (10, "0", "GPU-a", 1410, 1215),
            (11, "1", "GPU-b", 1410, 1215),
        ]
        self.assertEqual(monitor.summarize(10, 12, 1410)["0"]["samples"], 1)
        with self.assertRaises(ValueError):
            monitor.summarize(10, 11, 1410)
        with self.assertRaises(ValueError):
            monitor.summarize(10, 12, 1200)

    @unittest.skipUnless(
        os.environ.get("MINIMAX_RELEASE_INSPECTION"), "requires frozen MiniMax release"
    )
    def test_real_release_command_and_installed_observer(self):
        import tarfile

        src = Path(os.environ["MINIMAX_RELEASE_INSPECTION"])
        archive = src / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz"
        self.assertEqual(
            hashlib.sha256(archive.read_bytes()).hexdigest(), frozen.GRAPH_BUNDLE_SHA
        )
        for arm in "ABDE":
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                with tarfile.open(archive) as t:
                    t.extractall(root, filter="data")
                frozen.repair_wave(root / "import_wave.py")
                with (
                    patch.dict(sys.modules),
                    patch.object(sys, "path", [str(root), *sys.path]),
                ):
                    for name in ("b1_runner", "cohort"):
                        sys.modules.pop(name, None)
                    spec = importlib.util.spec_from_file_location(
                        "release", root / "run.py"
                    )
                    release = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(release)
                    if arm in "DE":
                        frozen.configure(
                            release.base, root / "cfg.json", "0,1,2,3,4,5,6,7"
                        )
                    frozen.enable_overlap(release)
                    if arm == "A":
                        frozen.enable_resident(release)
                    d = root / "overlay/sglang/srt/disaggregation"
                    d.mkdir(parents=True)
                    for name in ("decode.py", "file_handoff.py"):
                        (d / name).write_bytes(
                            (src / "tp8_file_consumer_v1/overlay" / name).read_bytes()
                        )
                    release.patch_overlay(root / "overlay")
                    self.assertIn(
                        "minimax_overlap import install_observer",
                        (d / "import_wave.py").read_text(),
                    )
                    cmd = command(
                        release.base,
                        NS(
                            arm=arm,
                            model=root,
                            port=31118,
                            context=16384,
                            mem_fraction=0.94,
                        ),
                        96,
                    )
                    self.assertIn(
                        {
                            "A": "benchmarks.minimax_resident",
                            "B": "elastic_kv.launch",
                            "D": "runtime.launch",
                            "E": "runtime.launch",
                        }[arm],
                        cmd,
                    )
                    self.assertEqual(
                        json.loads(cmd[cmd.index("--cuda-graph-config") + 1])["decode"][
                            "bs"
                        ],
                        [96],
                    )


if __name__ == "__main__":
    unittest.main()
