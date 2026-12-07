import contextvars
from functools import wraps
import json
import os
from pathlib import Path
import time


def vllm_batch(worker, batch, v2=False):
    counts = batch.num_scheduled_tokens
    cached = batch.scheduled_cached_reqs
    progress = dict(zip(cached.req_ids, cached.num_computed_tokens))
    def completed_prompt(rid):
        if v2:
            states = worker.req_states
            idx = states.req_id_to_index.get(rid)
            return idx is not None and progress[rid] >= states.prefill_len.np[idx]
        return rid in worker.requests and progress[rid] >= worker.requests[rid].num_prompt_tokens

    pure = bool(counts) and not batch.scheduled_new_reqs and not cached.resumed_req_ids and all(
        n == 1 and rid in progress and completed_prompt(rid) for rid, n in counts.items())
    return len(counts), pure


def install(module, engine):
    import torch
    active = contextvars.ContextVar("pressure_forward", default=None)
    replay = torch.cuda.CUDAGraph.replay

    @wraps(replay)
    def observed_replay(graph, *args, **kwargs):
        result = replay(graph, *args, **kwargs)
        state = active.get()
        if state is not None:
            state["segments"] += 1
        return result

    torch.cuda.CUDAGraph.replay = observed_replay
    if engine == "vllm_v2":
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
        for owner, name, kind in [(ModelCudaGraphManager, "run_fullgraph", "full"),
                                  (BreakableCUDAGraphCapture, "replay", "breakable")]:
            original_dispatch = getattr(owner, name)

            def instrument(dispatch, label):
                @wraps(dispatch)
                def wrapped(obj, *args, **kwargs):
                    result = dispatch(obj, *args, **kwargs)
                    state = active.get()
                    if state is not None:
                        state[label] += 1
                        if label == "full":
                            desc = args[0] if args else kwargs["desc"]
                            state["bucket"] = int(desc.num_tokens)
                    return result
                return wrapped

            setattr(owner, name, instrument(original_dispatch, kind))

    cls, method = ((module.ModelRunner, "forward") if engine == "sglang"
                   else (module.GPUModelRunner, "execute_model"))
    original = getattr(cls, method)
    stream = None

    @wraps(original)
    def observed(worker, *args, **kwargs):
        nonlocal stream
        batch = args[0] if args else kwargs.get("forward_batch" if engine == "sglang" else "scheduler_output")
        dummy = args[2] if len(args) > 2 else kwargs.get("dummy_run", False)
        profile = args[4] if len(args) > 4 else kwargs.get("is_profile", False)
        if batch is None or (engine == "vllm_v2" and (dummy or profile)):
            return original(worker, *args, **kwargs)
        size, pure = ((int(batch.batch_size), batch.forward_mode.is_decode()) if engine == "sglang"
                      else vllm_batch(worker, batch, engine == "vllm_v2"))
        graphs = dict(segments=0, full=0, breakable=0, bucket=0)
        token = active.set(graphs)
        start = time.monotonic_ns()
        try:
            result = original(worker, *args, **kwargs)
        finally:
            active.reset(token)
        end = time.monotonic_ns()
        if stream is None:
            rank = torch.distributed.get_rank()
            dest = Path(os.environ["HISPARSE_PRESSURE_TRACE"])
            stream = (dest / f"rank-{rank}.jsonl").open("x", buffering=1)
        count = graphs["segments"]
        if engine == "vllm_v2" and not graphs["full"]:
            count = 0
        row = [start, end, size, bool(pure), count]
        if engine == "vllm_v2":
            row.append(graphs)
        stream.write(json.dumps(row) + "\n")
        return result

    setattr(cls, method, observed)
