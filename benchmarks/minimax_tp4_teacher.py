"""Run and compare private TP4 or explicit same-capsule TP8 MiniMax teacher diagnostics."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
import re
import sys

from benchmarks.minimax_kv_budget import ENV as KV_BUDGET_ENV
from benchmarks import minimax_tp4_teacher_worker as worker_module
from benchmarks.minimax_tp4_teacher_worker import (
    BLOCK_SIZE, ENV, LAYERS, TOPK_WIDTH, TP, digest_ids, forced_steps, validate_batch, validate_graph_input_proof,
    validate_proof_modes, validate_tp,
)
from benchmarks.minimax_tp8_teacher import metrics

THRESHOLD = 1e-3


def read(path):
    return json.loads(path.read_bytes())


def declared_execution(env, projection, *, kv_tail_proof=False):
    raw = env.get(KV_BUDGET_ENV)
    if raw is not None and (not raw.isascii() or not raw.isdecimal() or int(raw) <= 0):
        raise ValueError(f"{KV_BUDGET_ENV} must be unset or a positive decimal count")
    declaration = dict(gpu_kv_budget_bytes=None if raw is None else int(raw),
                       steady_residency_env=env.get("MM_STEADY_RESIDENCY"),
                       worker_sha256=sha256(Path(worker_module.__file__).read_bytes()).hexdigest(),
                       projection=projection)
    if kv_tail_proof:
        from benchmarks import minimax_kv_tail_proof

        declaration["kv_tail_helper_sha256"] = sha256(Path(minimax_kv_tail_proof.__file__).read_bytes()).hexdigest()
    return declaration


def budget_receipts(log_path, declared, tp=TP):
    if not log_path.is_file():
        return dict(status="not_attested", reason="worker log missing")
    events = {"profile": {}, "config": {}}
    with log_path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if '"minimax_kv_budget_' not in line:
                continue
            prefix, _, payload = line.partition("{")
            try:
                event = json.loads("{" + payload)
            except ValueError:
                continue
            kind = event.get("event", "").removeprefix("minimax_kv_budget_")
            if kind not in events:
                continue
            match = re.search(r"\bTP[ =:]?(\d+)\b", prefix)
            if match is None:
                continue
            rank = int(match[1])
            if rank not in range(tp) or rank in events[kind]:
                raise ValueError("invalid or duplicate fixed KV budget rank receipt")
            events[kind][rank] = event
    if declared is None:
        if any(events.values()):
            raise ValueError("engine reported a fixed KV budget that was declared unset")
        return dict(status="unset_unfixed", target_bytes=None)
    for bucket in events.values():
        if any(event.get("target_bytes") != declared for event in bucket.values()):
            raise ValueError("engine fixed KV target differs from teacher declaration")
    if any(set(bucket) != set(range(tp)) for bucket in events.values()):
        return dict(status="not_attested", target_bytes=declared, reason="incomplete rank-tagged budget receipts")
    profile, config = events["profile"], events["config"]
    available = [profile[rank].get("profiled_bytes") for rank in range(tp)]
    if any(type(value) is not int or value < declared for value in available) or any(
        event.get("world_votes") != [[declared, value, None] for value in available] for event in profile.values()
    ):
        raise ValueError("worker fixed KV budget votes do not match available bytes")
    pools = {name: [config[rank].get(name) for rank in range(tp)]
             for name in ("max_total_num_tokens", "max_running_requests")}
    if any(type(value) is not int or value <= 0 for values in pools.values() for value in values):
        raise ValueError("worker fixed KV budget pool config is incomplete")
    return dict(status="attested", target_bytes=declared, profiled_bytes_per_rank=available,
                **{f"{name}_per_rank": values for name, values in pools.items()})


def verify_execution(roots, configs, native_repeat):
    declared = [cfg.get("execution") for cfg in configs]
    tail_modes = [validate_proof_modes(cfg)[1] for cfg in configs]
    if any(tail_modes):
        digests = [record.get("kv_tail_helper_sha256") if isinstance(record, dict) else None for record in declared]
        if (not all(tail_modes) or any(not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None
                                      for value in digests) or digests[0] != digests[1]):
            raise ValueError("teacher KV tail runs lack the same attested helper source SHA-256")
    if any(record is None for record in declared):
        return dict(status="not_attested", reason="historical teacher config lacks execution declaration",
                    declarations=declared)
    for record, cfg in zip(declared, configs, strict=True):
        if record["projection"] != cfg["projection"]:
            raise ValueError("teacher execution projection differs from the frozen projection")
    shared = ("gpu_kv_budget_bytes", "worker_sha256", "projection")
    if native_repeat:
        shared += ("steady_residency_env",)
    if any(declared[0][key] != declared[1][key] for key in shared):
        raise ValueError("teacher runs declare different execution settings or KV budgets")
    target = declared[0]["gpu_kv_budget_bytes"]
    actual = [budget_receipts(root / "worker/server.log", target, validate_tp(cfg))
              for root, cfg in zip(roots, configs, strict=True)]
    status = "attested" if all(row["status"] == "attested" for row in actual) else "not_attested"
    if native_repeat and status == "attested" and any(actual[0][key] != actual[1][key] for key in (
        "max_total_num_tokens_per_rank", "max_running_requests_per_rank"
    )):
        raise ValueError("native repeat actual pool configs differ")
    return dict(status=status, declarations=declared, actual=actual)


def teacher_tokens(entries, source, identity, steps, *, tp=TP, capsule=None, native_reference=False):
    from benchmarks.minimax_steady_window import OUTPUT

    rids = [entry["rid"] for entry in entries]
    proof = read(source / "complete.json")
    raw = read(source / "private-client-outputs.json")
    source_arm = "ref" if native_reference else "B"
    raw_rids = [row["rid"] if "rid" in row else row["meta_info"]["id"] for row in raw]
    if (proof["arm"] != source_arm or proof["tp_size"] != tp or proof["identity"] != identity
            or (not native_reference and proof["batch"] != len(entries)) or proof.get("timing_qualified") is False
            or raw_rids != rids or not 1 <= steps < OUTPUT
            or proof.get("tp8_capsule_sha256") != capsule
            or (tp == 8 and (not isinstance(capsule, str) or re.fullmatch(r"[a-f0-9]{64}", capsule) is None))
            or (tp == TP and (capsule is not None or native_reference))):
        raise ValueError("teacher source differs from the same-TP sealed capsule or request batch")
    results = []
    for entry, receipt, row in zip(entries, proof["outputs"], raw, strict=True):
        ids = row["output_ids"]
        if (len(ids) != OUTPUT or ids[0] != entry["first"] or receipt["rid"] != entry["rid"]
                or receipt["count"] != OUTPUT or receipt["first"] != ids[0]
                or receipt["sha256"] != digest_ids(ids[1:])):
            raise ValueError("teacher source output differs from completed native B proof")
        results.append(ids[:steps + 1])
    return proof, results


def terminal(cfg, steady_receipt):
    batch = validate_batch(cfg)
    tp = validate_tp(cfg)
    _, tail_proof = validate_proof_modes(cfg)
    capsule = cfg.get("tp8_capsule_sha256")
    if tp == 8 and (not isinstance(capsule, str) or re.fullmatch(r"[a-f0-9]{64}", capsule) is None
                    or steady_receipt.get("tp8_capsule_sha256") != capsule or steady_receipt.get("tp_size") != tp):
        raise ValueError("missing same-TP8 prefill restore evidence")
    probes, root = cfg["probes"], Path(cfg["out"])
    steps = forced_steps(cfg)
    clean_mismatches = None
    for rank in range(tp):
        terminal_path = root / f"terminal-{rank}.json"
        if not terminal_path.is_file():
            raise ValueError(f"missing verified teacher worker rank {rank}")
        record = read(terminal_path)
        mismatches = record.pop("clean_mismatches")
        expected = dict(rank=rank, forwards=steps, samples=steps, prompt_verified=True)
        if tail_proof:
            expected["kv_tail_checked_steps"] = steps - 1
        if record != expected:
            raise ValueError("missing verified teacher worker coverage")
        if clean_mismatches is None:
            clean_mismatches = mismatches
        if clean_mismatches != mismatches or (cfg["arm"] != "B" and mismatches):
            raise ValueError("inconsistent clean-teacher reproduction receipts")
        tokens = cfg["tokens"]
        if cfg["arm"] == "B":
            by_step = {item["step"]: item["rows"] for item in mismatches}
            if list(by_step) != sorted(set(by_step)) or len(by_step) != len(mismatches) or any(
                not 1 <= step <= steps or not rows or rows != sorted(set(rows))
                or any(not 0 <= row < batch for row in rows) for step, rows in by_step.items()
            ):
                raise ValueError("invalid clean-teacher mismatch ordinals")
            for step in probes:
                actual = read(root / f"{step:03}-natural-{rank}.json")
                observed = [i for i, (a, b) in enumerate(zip(actual, [row[step] for row in tokens], strict=True))
                            if a != b]
                if observed != by_step.get(step, []):
                    raise ValueError("clean-teacher reproduction receipt disagrees with raw probe")
            if mismatches:
                first = read(root / f"first-clean-mismatch-{rank}.json")
                step = mismatches[0]["step"]
                raw_name = (f"{step:03}-raw-{rank}.pt" if step in probes
                            else f"first-clean-mismatch-raw-{rank}.pt")
                observed = [i for i, (a, b) in enumerate(zip(first["native"], [row[step] for row in tokens], strict=True))
                            if a != b]
                if ({key: first[key] for key in ("step", "rows")} != mismatches[0]
                        or observed != first["rows"] or first["raw"] != raw_name or not (root / raw_name).is_file()):
                    raise ValueError("missing first clean-teacher mismatch evidence")
    if steady_receipt["arm"] != cfg["arm"] or steady_receipt["batch"] != batch:
        raise ValueError("terminal matched workload differs from teacher setup")
    clean_reproduction = None
    if cfg["arm"] == "B":
        clean_reproduction = dict(passed=not clean_mismatches, mismatch_steps=len(clean_mismatches),
                                  mismatch_rows=sum(len(item["rows"]) for item in clean_mismatches),
                                  first_mismatch_step=clean_mismatches[0]["step"] if clean_mismatches else None)
    base = dict(arm=cfg["arm"], tp_size=tp, batch=batch, identity=cfg["identity"], probes=probes,
                forced_steps=steps, timing_qualified=False, native_overlap_graph_verified=True,
                diagnostic_only=True, clean_reproduction=clean_reproduction)
    if tp == 8:
        base.update(tp8_capsule_sha256=capsule, same_tp8_prefill_restore_verified=True,
                    verified_import_rank_requests=batch * tp)
    if tail_proof:
        base["kv_tail_checked_steps_per_rank"] = steps - 1
    return base


def run(source, probes, *, teacher_tp8=False, graph_input_proof=False, kv_tail_proof=False):
    from benchmarks import minimax_pd_steady as steady

    validate_proof_modes(dict(graph_input_proof=graph_input_proof, kv_tail_proof=kv_tail_proof))
    original_run = steady.run
    original_publish = steady.publish_summary

    def instrument_run(a, runner):
        tp = 8 if teacher_tp8 else TP
        tp8_restore = getattr(a, "restore_native_tp8", False)
        if (a.arm not in ("B", "D") or steady.tensor_parallel_size(a) != tp
                or (a.reference is not None) != teacher_tp8 or tp8_restore != teacher_tp8
                or not a.execute or a.stream
                or steady.OUTPUT != 513 or os.environ.get("MM_SGL_NATIVE_SELECTION") == "1"
                or os.environ.get("MM_SGL_MISS_AUDIT") == "1"):
            raise ValueError("teacher requires matching B/D TP geometry, same-TP8 restore when selected, and fixed decode work")
        service = runner.base.service
        cfg = None

        def instrument_service(cmd, env, worker, port):
            nonlocal cfg
            entries = read(Path(env["MM_WAVE_SPEC"]))
            identity = steady.wave_identity(entries, tp)
            capsule = env.get("MM_TP8_NATIVE_SHA")
            native_reference = teacher_tp8 and source.resolve() == a.reference.resolve()
            steps = forced_steps(dict(probes=probes, kv_tail_proof=kv_tail_proof))
            proof, tokens = teacher_tokens(entries, source, identity, steps, tp=tp,
                                           capsule=capsule, native_reference=native_reference)
            projection = steady.projection_request(getattr(a, "sm80_marlin_projections", None))
            if not steady.same_projection_request(proof, projection):
                raise ValueError("teacher requires the clean B projection backend and extension")
            root = a.out.resolve() / "teacher"
            root.mkdir(mode=0o700)
            cfg = dict(out=str(root), identity=identity, arm=a.arm, probes=probes, batch=len(entries),
                       tp_size=tp, tp8_capsule_sha256=capsule, teacher_source_arm=proof["arm"],
                       graph_input_proof=graph_input_proof, kv_tail_proof=kv_tail_proof,
                       rids=[row["rid"] for row in entries], input_sha=[row["input_sha"] for row in entries],
                       lengths=[row["length"] for row in entries], tokens=tokens,
                       projection=projection, execution=declared_execution(env, projection, kv_tail_proof=kv_tail_proof),
                       reference_config=sha256((source / "complete.json").read_bytes()).hexdigest())
            validate_batch(cfg)
            path = root / "config.json"
            runner.base.save(path, cfg)
            probe = Path(__file__).resolve().parent / "minimax_tp4_teacher_probe"
            return service(cmd, dict(env, **{ENV: str(path)},
                                      PYTHONPATH=str(probe) + os.pathsep + env["PYTHONPATH"]), worker, port)

        def diagnostic_publish(base, _args, out, summary, _results):
            # The driver's live import checks and client coverage have passed.
            # A forced sequence has no natural-output or performance certificate.
            if (not summary["client_outputs_verified"] or summary["identity"] != cfg["identity"]
                    or len(summary["rank_gpu_uuids"]) != tp):
                raise ValueError("teacher terminal lacks verified steady workload")
            base.save(out / "teacher-complete.json", terminal(cfg, summary))

        runner.base.service, steady.publish_summary = instrument_service, diagnostic_publish
        try:
            return original_run(a, runner)
        finally:
            runner.base.service, steady.publish_summary = service, original_publish

    steady.run = instrument_run
    try:
        steady.main()
    finally:
        steady.run = original_run


def compare_topk(baseline, candidate, lengths, step, selector_geometry):
    import torch

    if (baseline.shape != candidate.shape or baseline.shape != (LAYERS, len(lengths), TOPK_WIDTH)
            or baseline.dtype not in (torch.int32, torch.int64) or candidate.dtype != baseline.dtype
            or not lengths or len(selector_geometry) != LAYERS):
        raise ValueError("teacher TopK shape mismatch")
    issues = [dict(illegal_ids=0, duplicate_ids=0, non_padding_after_padding=0,
                   wrong_valid_count_rows=0, missing_forced_ids=0) for _ in range(2)]
    layers = []
    for layer, (base_layer, candidate_layer, geometry) in enumerate(zip(
            baseline.tolist(), candidate.tolist(), selector_geometry, strict=True)):
        n_set, n_order = 0, 0
        block_size, width, init_blocks, local_blocks = geometry
        if ((block_size, width) != (BLOCK_SIZE, TOPK_WIDTH)
                or not (0 <= init_blocks <= width and 0 <= local_blocks <= width - init_blocks)):
            raise ValueError("invalid native TopK selector arguments")
        for left, right, length in zip(base_layer, candidate_layer, lengths, strict=True):
            limit = (length + step + block_size - 1) // block_size
            # Native merge selects min(topk, num_blocks) entries. The score
            # kernel boosts the initial and local candidates within that width.
            count = min(limit, width)
            if count <= 0:
                raise ValueError("invalid actual TopK sequence length")
            forced = set(range(min(init_blocks, limit))) | set(range(max(0, limit - local_blocks), limit))
            rows = []
            for values, issue in zip((left, right), issues, strict=True):
                valid = []
                padding = False
                for block in values:
                    if block == -1:
                        padding = True
                    elif 0 <= block < limit:
                        issue["non_padding_after_padding"] += padding
                        valid.append(block)
                    else:
                        issue["illegal_ids"] += 1
                issue["duplicate_ids"] += len(valid) - len(set(valid))
                issue["wrong_valid_count_rows"] += len(valid) != count
                issue["missing_forced_ids"] += len(forced.difference(valid))
                rows.append(valid)
            a, b = rows
            n_set += set(a) != set(b)
            n_order += a != b
        layers.append(dict(layer=layer, ordered_mismatch_rows=n_order, set_mismatch_rows=n_set,
                           order_only_rows=n_order - n_set))
    return dict(**{name: sum(layer[name] for layer in layers) for name in (
                    "ordered_mismatch_rows", "set_mismatch_rows", "order_only_rows")},
                baseline_issues=issues[0], candidate_issues=issues[1], layers=layers)


def logits_diagnostics(logits, ids):
    """Rank-zero payloads are full vocab; other ranks corroborate through the digest."""
    import torch

    baseline, candidate = logits
    old_ids, new_ids = ids
    numerical = metrics(baseline, candidate)
    top_masks = [tensor == tensor.amax(dim=1, keepdim=True) for tensor in logits]
    top_counts = [mask.sum(dim=1).tolist() for mask in top_masks]
    canonical = [tensor.argmax(dim=1).tolist() for tensor in logits]
    row_reports = []
    for row, values in enumerate(numerical):
        reference_rms = float(baseline[row].double().square().mean().sqrt())
        relative_l2 = values["rms"] / reference_rms if reference_rms else (0.0 if not values["rms"] else None)
        old, new = old_ids[row], new_ids[row]
        row_reports.append(dict(
            row=row, max_abs=values["max_abs"], rms=values["rms"], relative_l2=relative_l2,
            baseline_margin=values["base_margin"], candidate_margin=values["candidate_margin"],
            baseline_exact_max_count=top_counts[0][row], candidate_exact_max_count=top_counts[1][row],
            canonical_argmax_mismatch=canonical[0][row] != canonical[1][row],
            native_argmax_mismatch=old != new,
            native_mismatch_compatible_with_ties=old != new and bool(top_masks[0][row, new] and top_masks[1][row, old]),
            baseline_gap_to_candidate_sample=float(baseline[row, old].double() - baseline[row, new].double()),
            candidate_gap_to_baseline_sample=float(candidate[row, new].double() - candidate[row, old].double()),
        ))
    total_rms = float(torch.tensor([row["rms"] for row in row_reports], dtype=torch.float64).square().mean().sqrt())
    rel = [row["relative_l2"] for row in row_reports if row["relative_l2"] is not None]
    return dict(rows=row_reports, max_abs=max(row["max_abs"] for row in row_reports), rms=total_rms,
                max_row_relative_l2=max(rel) if rel else None,
                undefined_relative_l2_rows=len(row_reports) - len(rel),
                canonical_argmax_mismatches=sum(row["canonical_argmax_mismatch"] for row in row_reports),
                native_top1_differences=sum(row["native_argmax_mismatch"] for row in row_reports),
                native_mismatches_compatible_with_ties=sum(row["native_mismatch_compatible_with_ties"] for row in row_reports))


def verify_repeat_work(roots, batch, tp=TP):
    plans = [read(root / "plan.json") for root in roots]
    work = ("batch", "tp_size", "identity", "decode_outputs", "sglang_max_new_tokens", "steps", "warm",
            "host_budget_gib_per_rank", "requested_host_ratio")
    keys = [{key: plan[key] for key in work} for plan in plans]
    args = []
    for plan in plans:
        cmd = list(plan["cmd"])
        if "--port" in cmd:
            index = cmd.index("--port")
            del cmd[index:index + 2]
        args.append(cmd)
    if (keys[0] != keys[1] or args[0] != args[1] or plans[0]["arm"] != "B" or plans[1]["arm"] != "B"
            or (keys[0]["batch"], keys[0]["tp_size"], keys[0]["decode_outputs"], keys[0]["sglang_max_new_tokens"])
            != (batch, tp, 512, 513)):
        raise ValueError("native B repeats used different launch settings or decode budgets")
    return keys[0]


def validate_tail_snapshot(tail, step, rank, cfg, graph_input, journal=None):
    import torch

    from benchmarks.minimax_kv_tail_proof import checked_layers_for, expected_previous_records, source_shape

    if not isinstance(tail, dict) or tail.get("schema") != "minimax-previous-token-backup-v1":
        raise ValueError(f"missing or invalid teacher KV tail proof for rank {rank} at D{step}")
    if (type(tail.get("step")) is not int or type(tail.get("rank")) is not int
            or (tail["step"], tail["rank"]) != (step, rank)
            or tail.get("timing_qualified") is not False or tail.get("resident_host_not_compared") is not True):
        raise ValueError("invalid KV tail probe identity or scope")
    batch = cfg["batch"]

    def tensor(key, dtype, shape):
        value = tail.get(key)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                or value.dtype != dtype or value.shape != shape):
            raise ValueError(f"invalid KV tail {key} dtype, device, or shape")
        return value

    records = tensor("records", torch.int64, (batch,))
    if records.tolist() != expected_previous_records(cfg["lengths"], step):
        raise ValueError("KV tail record ordinals differ from the sealed prefix")
    slots = tensor("request_slots", torch.int64, (batch,))
    if slots.tolist() != graph_input["staged"]["req_pool_indices"]:
        raise ValueError("KV tail request slots differ from live Graph staging")
    if bool((tensor("host_indices", torch.int64, (batch,)) < 0).any()):
        raise ValueError("invalid KV tail host row")

    modes = tail.get("modes")
    checked = checked_layers_for(modes, cfg["arm"])
    declared = tail.get("checked_layers")
    if not isinstance(declared, list) or any(type(layer) is not int for layer in declared) or declared != checked:
        raise ValueError("KV tail checked layers differ from offloaded modes")

    shape = source_shape(batch)
    source = tensor("source", torch.bfloat16, shape)
    backed = tensor("backed", torch.bfloat16, (2, len(checked), *shape[2:]))
    declared_equal = tensor("byte_equal", torch.bool, (2, len(checked), batch))
    source_bytes = source[:, checked].contiguous().view(torch.uint8)
    host_bytes = backed.contiguous().view(torch.uint8)
    actual_equal = (source_bytes == host_bytes).flatten(3).all(dim=-1)
    if not torch.equal(declared_equal, actual_equal) or not bool(actual_equal.all()):
        raise ValueError("KV tail saved host bytes differ from device source or declared equality")
    if journal is not None:
        digest = sha256(source.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        if (journal["sha256"] != digest or journal["checked_layers"] != checked or journal["modes"] != modes
                or any(journal[key] != tail[key].tolist() for key in ("records", "request_slots", "host_indices"))):
            raise ValueError("KV tail saved probe differs from its verified journal entry")
    return dict(host_compared_layers=len(checked), resident_host_not_compared_layers=LAYERS - len(checked))


def compare(baseline, candidate, *, native_repeat=False, fixed_d=False):
    import torch

    roots = (baseline, candidate)
    if baseline.resolve() == candidate.resolve():
        raise ValueError("baseline and candidate must be distinct diagnostic runs")
    cfgs = [read(root / "teacher/config.json") for root in roots]
    left, right = cfgs
    batch = validate_batch(left)
    tp = validate_tp(left)
    capsule = left.get("tp8_capsule_sha256")
    if validate_batch(right) != batch:
        raise ValueError("B/D teacher batch sizes differ")
    if (validate_tp(right) != tp or right.get("tp8_capsule_sha256") != capsule
            or left.get("teacher_source_arm", "B") != right.get("teacher_source_arm", "B")
            or (tp == TP and capsule is not None)):
        raise ValueError("teacher runs have different TP or prefill capsule identity")
    graph_input_proof, kv_tail_proof = validate_proof_modes(left)
    if validate_proof_modes(right) != (graph_input_proof, kv_tail_proof):
        raise ValueError("teacher runs disagree on the Graph staging or KV tail proof mode")
    if fixed_d and (native_repeat or tp != 8 or not graph_input_proof):
        raise ValueError("fixed D teacher comparison requires TP8 Graph input proof")
    expected_arms = ["D", "D"] if fixed_d else ["B", "B" if native_repeat else "D"]
    if [cfg["arm"] for cfg in cfgs] != expected_arms or any(
        left[key] != right[key] for key in ("identity", "probes", "rids", "lengths", "input_sha",
                                          "tokens", "projection", "reference_config")
    ):
        raise ValueError("teacher pair has different arms, capsules or exact prefixes")
    matched_work = verify_repeat_work(roots, batch, tp) if native_repeat else None
    execution = verify_execution(roots, cfgs, native_repeat)
    if matched_work is not None and matched_work["identity"] != left["identity"]:
        raise ValueError("native repeat launch plan and teacher identity differ")
    clean_reproduction = []
    for root, cfg in zip(roots, cfgs, strict=True):
        receipt = read(root / "teacher-complete.json")
        if receipt != terminal(cfg | {"out": str(root / "teacher")}, receipt):
            raise ValueError("invalid teacher completion or Graph proof")
        clean_reproduction.append(receipt["clean_reproduction"])
    journals = None
    if kv_tail_proof:
        from benchmarks.minimax_kv_tail_proof import validate_source_journal

        journals = [{rank: validate_source_journal(root / "teacher", rank, cfg, forced_steps(cfg))
                     for rank in range(tp)} for root, cfg in zip(roots, cfgs, strict=True)]
    results = []
    for step in left["probes"]:
        input_sha = digest_ids([row[step - 1] for row in left["tokens"]])
        ranks, tail_ranks = [], []
        main = None
        for rank in range(tp):
            evidence = [torch.load(root / "teacher" / f"{step:03}-raw-{rank}.pt", weights_only=True,
                                   map_location="cpu") for root in roots]
            ids = [read(root / "teacher" / f"{step:03}-natural-{rank}.json") for root in roots]
            layout = [(row["logits_sha256"], row["logits_dtype"], row["vocab_size"]) for row in evidence]
            if any((row["step"], row["rank"], row["input_sha256"]) != (step, rank, input_sha) for row in evidence):
                raise ValueError("teacher observed different real ForwardBatch inputs")
            if graph_input_proof:
                for cfg, row in zip(cfgs, evidence, strict=True):
                    if "graph_input" not in row:
                        raise ValueError(f"missing teacher Graph staging proof for rank {rank} at D{step}")
                    validate_graph_input_proof(row["graph_input"], step, cfg)
            if kv_tail_proof and step >= 2:
                checked = [validate_tail_snapshot(row.get("kv_tail_proof"), step, rank, cfg, row["graph_input"],
                                                  journal[rank][step])
                           for cfg, row, journal in zip(cfgs, evidence, journals, strict=True)]
                tail_ranks.append(dict(rank=rank, baseline=checked[0], candidate=checked[1]))
            if rank == 0:
                main = layout, ids
                logits = [row["logits"] for row in evidence]
                for tensor, native, (digest, dtype, vocab) in zip(logits, ids, layout, strict=True):
                    if (tensor.shape != (batch, vocab) or str(tensor.dtype) != dtype
                            or sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() != digest
                            or len(native) != batch or any(not 0 <= i < vocab for i in native)
                            or any(tensor[i, index] != tensor[i].max() for i, index in enumerate(native))):
                        raise ValueError("invalid full logits or native temp0 argmax proof")
                numerical = logits_diagnostics(logits, ids)
            elif (layout, ids) != main:
                raise ValueError("TP ranks disagree on full logits or native temp0 samples")
            geometries = [row["selector_geometry"] for row in evidence]
            if geometries[0] != geometries[1]:
                raise ValueError("B/D used different native TopK selector arguments")
            ranks.append(compare_topk(evidence[0]["blocks"], evidence[1]["blocks"], left["lengths"], step,
                                      geometries[0]))
        results.append(dict(step=step, max_abs=numerical["max_abs"],
                            requests_above_threshold=sum(row["max_abs"] > THRESHOLD for row in numerical["rows"]),
                            native_top1_differences=numerical["native_top1_differences"],
                            logits=numerical, topk_per_rank=ranks,
                            graph_input_proof_ranks=tp if graph_input_proof else None,
                            kv_tail_proof_ranks=tp if kv_tail_proof and step >= 2 else None,
                            kv_tail_scope_per_rank=tail_ranks if kv_tail_proof and step >= 2 else None))
    comparison = "fixed_d" if fixed_d else "native_repeat" if native_repeat else "strict_candidate"
    return dict(timing_qualified=False, comparison=comparison,
                execution=execution,
                matched_repeat_work=matched_work,
                clean_reproduction=clean_reproduction[0],
                repeated_clean_reproduction=clean_reproduction[1] if native_repeat else None,
                identity=left["identity"], thresholds=dict(max_abs=THRESHOLD),
                teacher_source_arm=left.get("teacher_source_arm", "B"), tp8_capsule_sha256=capsule,
                kv_tail_checked_steps_per_rank=forced_steps(left) - 1 if kv_tail_proof else None,
                kv_tail_verified_journal_steps_per_rank=forced_steps(left) - 1 if journals is not None else None,
                batch=batch, tp_size=tp, layers=LAYERS, probes=results,
                passed=all(row["requests_above_threshold"] == 0 and row["native_top1_differences"] == 0
                           and all(not (sub["ordered_mismatch_rows"] or any(sub["baseline_issues"].values())
                                        or any(sub["candidate_issues"].values())) for sub in row["topk_per_rank"])
                           for row in results))


def compare_with_repeat(baseline, repeat, candidate):
    natural = compare(baseline, repeat, native_repeat=True)
    observed = compare(baseline, candidate)
    deltas = []
    for control, test in zip(natural["probes"], observed["probes"], strict=True):
        by_request = []
        for left, right in zip(control["logits"]["rows"], test["logits"]["rows"], strict=True):
            by_request.append(dict(row=left["row"], max_abs_excess=right["max_abs"] - left["max_abs"],
                                   rms_excess=right["rms"] - left["rms"]))
        by_rank = []
        for rank, (left, right) in enumerate(zip(control["topk_per_rank"], test["topk_per_rank"], strict=True)):
            by_rank.append(dict(rank=rank, ordered_excess=right["ordered_mismatch_rows"] - left["ordered_mismatch_rows"],
                                set_excess=right["set_mismatch_rows"] - left["set_mismatch_rows"]))
        deltas.append(dict(step=test["step"], max_abs_excess=test["max_abs"] - control["max_abs"],
                           rms_excess=test["logits"]["rms"] - control["logits"]["rms"],
                           native_argmax_mismatch_excess=test["native_top1_differences"] - control["native_top1_differences"],
                           rows_above_repeat_max_abs=sum(row["max_abs_excess"] > 0 for row in by_request),
                           per_request=by_request, per_rank=by_rank))
    return dict(timing_qualified=False, passed=observed["passed"], native_repeat=natural,
                strict_candidate=observed, per_probe_candidate_minus_repeat=deltas)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] in (["compare"], ["compare-repeat"]):
        native_repeat = sys.argv[1] == "compare-repeat"
        for key in ("baseline", "candidate", "out"):
            parser.add_argument("--" + key, type=Path, required=True)
        if not native_repeat:
            parser.add_argument("--repeat", type=Path)
        args = parser.parse_args(sys.argv[2:])
        repeat = getattr(args, "repeat", None)
        result = (compare_with_repeat(args.baseline, repeat, args.candidate) if repeat else
                  compare(args.baseline, args.candidate, native_repeat=native_repeat))
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        return 0 if native_repeat or result["passed"] else 1
    parser.add_argument("--teacher-from", type=Path, required=True)
    parser.add_argument("--teacher-tp8", action="store_true",
                        help="use explicit same-capsule TP8 restore and all eight rank checks")
    parser.add_argument("--teacher-graph-input-proof", action="store_true",
                        help="validate and privately save native Graph staging tensors at selected probes")
    parser.add_argument("--teacher-kv-tail-proof", action="store_true",
                        help="check prior KV tail on every real D step after D1; requires Graph input proof")
    parser.add_argument("--teacher-probes", default="1,33,96,192,256")
    args, steady_args = parser.parse_known_args()
    sys.argv[1:] = steady_args
    try:
        probes = sorted(set(map(int, args.teacher_probes.split(","))))
    except ValueError:
        parser.error("teacher probes must be comma-separated decode ordinals")
    if not probes or probes[0] < 1 or probes[-1] > 512:
        parser.error("teacher probe ordinals must be within 1..512")
    if args.teacher_kv_tail_proof and not args.teacher_graph_input_proof:
        parser.error("--teacher-kv-tail-proof requires --teacher-graph-input-proof")
    run(args.teacher_from, probes, teacher_tp8=args.teacher_tp8, graph_input_proof=args.teacher_graph_input_proof,
        kv_tail_proof=args.teacher_kv_tail_proof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
