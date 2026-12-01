"""Low-volume execution evidence for the pinned MiniMax TP8 virtual-PD wave."""
import hashlib
import inspect
import json
import os
from pathlib import Path


def install_observer(scheduler, cohort, dest):
    from sglang.srt.disaggregation import import_replay
    from sglang.srt.model_executor import model_runner as model
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend
    from sglang.srt.runtime_context import get_parallel

    # Require execution inside the native overlap loop. A flag or captured graph alone
    # tells us nothing about the loop or backend that actually processes this wave.
    frame = inspect.currentframe().f_back
    loop = inspect.unwrap(scheduler.event_loop_overlap_disagg_decode.__func__).__code__
    while frame is not None and frame.f_code is not loop:
        frame = frame.f_back
    if (frame is None or frame.f_locals.get("self") is not scheduler or not scheduler.enable_overlap
            or scheduler.schedule_stream.cuda_stream == scheduler.forward_stream.cuda_stream):
        raise RuntimeError("wave did not enter native PD overlap with distinct CUDA streams")
    del frame
    root = Path(model.__file__).resolve().parent
    pins = dict(import_replay.PINS, **{"model_runner.py":"c3e8e4cab00b8d6a4303c8332ff5e2fea4618c57000aa2c9b4b78b42eeaab6a7"})
    for path, sha in pins.items():
        if hashlib.sha256((root/path).read_bytes()).hexdigest() != sha:
            raise ValueError(f"unsupported graph dispatch source {path}")
    p = get_parallel()
    if "MM_STEADY_STEPS" in os.environ:
        from benchmarks.minimax_steady_window import install
        return install(scheduler,cohort,dest,model,FullCudaGraphBackend,p)
    if p.tp_size != 8 or len(cohort) != 8:
        raise ValueError("requires TP8 and B8")
    rows = []
    eligible_steps = []
    native_policy = scheduler.is_disable_overlap_for_batch

    def overlap_policy(batch, *args, **kwargs):
        disabled = native_policy(batch, *args, **kwargs)
        if batch is not None and batch.forward_mode.is_decode():
            ids = [q.rid for q in batch.reqs]
            if any(r in cohort for r in ids):
                if disabled or ids != cohort:
                    raise RuntimeError("native scheduler serialized or changed the B8 wave")
                eligible_steps.append(tuple(ids))
        return disabled

    scheduler.is_disable_overlap_for_batch = overlap_policy
    def write(row):
        rows.append(row)
        if len(eligible_steps) != len(rows):
            raise RuntimeError("graph forward and native overlap policy disagree")
        # Seven decode launches produce the seven tokens after P's boundary. Native
        # overlap may enqueue an eighth before processing the previous batch result.
        if len(rows) >= 7:
            path = dest / f"overlap-rank-{p.tp_rank}.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(dict(native_pd_overlap=True, distinct_streams=True, eligible_steps=len(eligible_steps), rows=rows)))
            os.replace(temp, path)

    FullCudaGraphBackend.replay = import_replay.wrap_backend(FullCudaGraphBackend.replay)
    model.ModelRunner.forward = import_replay.wrap_model(model.ModelRunner.forward, [cohort],
                                                        lambda: (p.tp_rank,p.tp_size), write)


def verify(events, entries):
    rids = [e["rid"] for e in entries]
    tags = [hashlib.sha256(r.encode()).hexdigest()[:20] for r in rids]
    count = None
    if len(set(rids)) != 8:
        raise ValueError("requires eight distinct imported requests")
    for rank in range(8):
        record = json.loads((events/f"overlap-rank-{rank}.json").read_bytes())
        rows = record["rows"]
        if (record["native_pd_overlap"] is not True or record["distinct_streams"] is not True
                or record["eligible_steps"] != len(rows) or len(rows) not in (7,8) or count not in (None,len(rows))):
            raise ValueError("missing overlap dispatch or inconsistent trailing launch")
        count = len(rows)
        for step,row in enumerate(rows,1):
            if row != dict(rank=rank,wave=0,decode_ordinal=step,raw_B=8,rid_tags=tags,
                           seq_lens=[e["length"]+step for e in entries],branch="full_graph_replay_returned",
                           capture_bucket=8):
                raise ValueError(f"unexpected real graph dispatch on rank {rank}, step {step}")
        for e in entries:
            receipt = json.loads((events/e["rid"]/f"import-rank-{rank}.json").read_bytes())
            if receipt != dict(rank=rank,manifest=e["sha"],rid_sha256=hashlib.sha256(e["rid"].encode()).hexdigest(),
                               rows=e["length"],readback_layers=60,first_token=e["first"]):
                raise ValueError("file import readback mismatch")
    return dict(native_pd_overlap=True,actual_B=8,import_readbacks=64,tp_ranks=8,
                actual_graph_replay=dict(returned_replays=count*8,steps_per_rank=count,raw_B=8,capture_bucket=8))
