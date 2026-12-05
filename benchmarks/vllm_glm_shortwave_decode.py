"""Client-side offline decode timing for the TP4 GLM shortwave child."""

from copy import copy
import json
import os
from pathlib import Path
from time import perf_counter_ns

from benchmarks.pd_client_cadence import summarize_fixed_window

BATCH, WARM, END = 4, 32, 128
PROFILE_START, PROFILE_END = 63, 80


class ShortwaveProfileWorker:
    """Named worker RPCs for the profiled receiver."""

    def glm_shortwave_capture_start(self):
        return _capture_start(self)

    def glm_shortwave_capture_stop(self):
        return _capture_stop(self)


def _capture_start(worker):
    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    rank = torch.distributed.get_rank()
    runner = worker.model_runner
    execute = runner.execute_model
    fullgraph = ModelCudaGraphManager.run_fullgraph
    state = {"steps": 0, "buckets": []}

    def timed_replay(manager, desc):
        state["buckets"].append(int(desc.num_tokens))
        return fullgraph(manager, desc)

    def timed_execute(scheduler_output, *args, **kwargs):
        scheduled = scheduler_output.num_scheduled_tokens
        if len(scheduled) != BATCH or any(n != 1 for n in scheduled.values()):
            raise RuntimeError("GLM profile window is not pure B4 decode")
        state["steps"] += 1
        ordinal = PROFILE_START + state["steps"]
        with torch.cuda.nvtx.range(f"glm-side/rank={rank}/D={ordinal}/B={BATCH}"):
            return execute(scheduler_output, *args, **kwargs)

    worker._glm_shortwave_profile = (execute, fullgraph, state)
    runner.execute_model = timed_execute
    ModelCudaGraphManager.run_fullgraph = timed_replay
    _capture_boundary(torch, "Start")
    return rank


def _capture_boundary(torch, phase):
    from vllm.distributed import get_tp_group

    torch.cuda.synchronize()
    torch.distributed.barrier(group=get_tp_group().cpu_group)
    torch.cuda.check_error(getattr(torch.cuda.cudart(), f"cudaProfiler{phase}")())
    torch.distributed.barrier(group=get_tp_group().cpu_group)


def _capture_stop(worker):
    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

    _capture_boundary(torch, "Stop")
    execute, fullgraph, state = worker._glm_shortwave_profile
    worker.model_runner.execute_model = execute
    ModelCudaGraphManager.run_fullgraph = fullgraph
    del worker._glm_shortwave_profile
    return dict(rank=torch.distributed.get_rank(), **state)


def run_decode(llm, prompts, params, root):
    """Run one offline cohort and return its final outputs in input order.

    The D32 anchor and each ordinal through D128 must advance all four
    outputs together in one engine step. Empty output iterations contribute
    elapsed wall time. The receipt describes client-visible progress.
    """
    prompts = list(prompts)
    if len(prompts) != BATCH:
        raise ValueError("shortwave decode requires exactly four prompts")
    if params.n != 1 or (params.max_tokens is not None and params.max_tokens < END):
        raise ValueError("shortwave decode requires one completion per prompt through D128")
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise ValueError("shortwave decode requires an idle engine")

    request_ids = [str(next(llm.request_counter)) for _ in prompts]
    for request_id, prompt in zip(request_ids, prompts):
        if isinstance(prompt, (list, tuple)):
            prompt = dict(prompt_token_ids=list(prompt))
        sampling = copy(params)
        # LLM.generate configures FINAL_ONLY. Keep the original sampling
        # settings and request the cumulative completion at each step.
        sampling.output_kind = type(params.output_kind).CUMULATIVE
        engine.add_request(request_id, prompt, sampling)

    events = {request_id: [] for request_id in request_ids}
    final = {}
    measured_ordinals = []
    profile = os.environ.get("VLLM_GLM_SHORTWAVE_PROFILE") == "1"
    profile_receipt = None
    origin_ns = perf_counter_ns()
    while engine.has_unfinished_requests():
        outputs = engine.step()
        arrived_ns = perf_counter_ns() - origin_ns
        progress = {}
        for output in outputs:
            request_id = output.request_id
            if request_id not in events or request_id in final or len(output.outputs) != 1:
                raise ValueError("unexpected shortwave request output")
            ordinal = len(output.outputs[0].token_ids)
            previous = events[request_id][-1][0] if events[request_id] else 0
            if ordinal < previous or (ordinal > previous and request_id in progress):
                raise ValueError("nonmonotonic or duplicated shortwave step output")
            if ordinal > previous:
                events[request_id].append((ordinal, arrived_ns))
                progress[request_id] = ordinal
            if output.finished:
                final[request_id] = output
        if any(WARM <= ordinal <= END for ordinal in progress.values()):
            ordinals = set(progress.values())
            if len(progress) != BATCH or len(ordinals) != 1:
                raise ValueError("shortwave decode window contains split or skewed output progress")
            ordinal = ordinals.pop()
            measured_ordinals.append(ordinal)
            if profile and ordinal == PROFILE_START:
                ranks = engine.collective_rpc("glm_shortwave_capture_start", timeout=90)
                if sorted(ranks) != list(range(4)):
                    raise RuntimeError("GLM profile did not start on all four ranks")
            if profile and ordinal == PROFILE_END:
                profile_receipt = engine.collective_rpc("glm_shortwave_capture_stop", timeout=90)

    if len(final) != BATCH or measured_ordinals != list(range(WARM, END + 1)):
        raise ValueError("shortwave decode did not finish the complete B4 D32–D128 window")
    cadence = summarize_fixed_window(events, batch=BATCH, warm=WARM, steps=END - WARM)
    receipt = dict(
        clock="offline_engine_step_output_perf_counter_ns",
        observed_output_batch=BATCH,
        start_ordinal=WARM,
        end_ordinal=END,
        intervals=END - WARM,
        step_p50_ms=cadence["wave_tpot_p50_ms"],
        step_p95_ms=cadence["wave_tpot_p95_ms"],
        window_seconds=cadence["whole_window_seconds"],
        decode_tokens_s=cadence["whole_window_tokens_s"],
    )
    if profile:
        expected = PROFILE_END - PROFILE_START
        if not profile_receipt or sorted(r["rank"] for r in profile_receipt) != list(range(4)):
            raise RuntimeError("GLM profile did not close on all four ranks")
        if any(r["steps"] != expected or r["buckets"] != [BATCH] * expected for r in profile_receipt):
            raise RuntimeError("GLM profile did not replay the B4 graph on every measured dispatch")
        receipt["profile"] = {"first": PROFILE_START + 1, "last": PROFILE_END, "ranks": profile_receipt}
    with (Path(root) / "shortwave-decode-timing.json").open("x", encoding="utf-8") as report:
        json.dump(receipt, report, indent=2)
        report.write("\n")
    return [final[request_id] for request_id in request_ids]
