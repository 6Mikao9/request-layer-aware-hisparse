"""Private same-prefix teacher probes installed before SGLang Graph capture."""

from functools import lru_cache, wraps
from hashlib import sha256
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

from benchmarks.minimax_tp8_teacher_worker import MR, OPS, PINS

ENV = "MM_TP4_TEACHER_CONFIG"
GRAPH = "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
GRAPH_SHA256 = "82652e80a5b1e9d4fa6e49e8ec6daf707afc18a7fe0a8d7b7008358f824ae0f2"
GRAPH_FIELDS = ("input_ids", "positions", "seq_lens", "req_pool_indices", "out_cache_loc", "seq_lens_cpu")
TP = 4  # legacy default for receipts without an explicit TP size
LAYERS = 60
BLOCK_SIZE = 128
TOPK_TOKENS = 2048
TOPK_WIDTH = TOPK_TOKENS // BLOCK_SIZE
SENTINEL = -2147483648
DECODE_STEPS = 512
snapshots = {}
selector_geometry = {}
forwarded = 0
sampled = 0
prompt_verified = False
clean_mismatches = []
pending_logits = None
prompt_slots = None
active_graph_probe = None
tail_checked = 0


def digest_ids(ids):
    return sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def config():
    cfg = json.loads(Path(os.environ[ENV]).read_bytes())
    cfg["batch"] = validate_batch(cfg)
    cfg["tp_size"] = validate_tp(cfg)
    validate_proof_modes(cfg)
    return cfg


def validate_batch(cfg):
    # Existing B32 receipts predate the explicit batch field. Only that
    # historical shape is accepted when the field is absent.
    batch = cfg.get("batch", 32)
    if (type(batch) is not int or batch < 1
            or any(len(cfg[key]) != batch for key in ("rids", "lengths", "input_sha", "tokens"))
            or len(set(cfg["rids"])) != batch):
        raise ValueError("teacher batch differs from its sealed request rows")
    return batch


def validate_tp(cfg):
    tp = cfg.get("tp_size", TP)
    if type(tp) is not int or tp not in (4, 8):
        raise ValueError("teacher requires explicit TP4 or TP8 geometry")
    return tp


def validate_proof_modes(cfg):
    graph = cfg.get("graph_input_proof", False)
    tail = cfg.get("kv_tail_proof", False)
    if type(graph) is not bool or type(tail) is not bool or (tail and not graph):
        raise ValueError("teacher KV tail proof requires Graph input proof")
    return graph, tail


def forced_steps(cfg):
    return DECODE_STEPS if cfg.get("kv_tail_proof", False) else cfg["probes"][-1]


def check_prompt_rows(requests, cfg):
    if [req.rid for req in requests] != cfg["rids"]:
        raise ValueError("teacher import request order differs from sealed cohort")
    for req, length, wanted in zip(requests, cfg["lengths"], cfg["input_sha"], strict=True):
        if len(req.origin_input_ids) != length or digest_ids(req.origin_input_ids) != wanted:
            raise ValueError("teacher live prompt differs from sealed P input")


def wrap_observer(original):
    @wraps(original)
    def install(scheduler, cohort, *args, **kwargs):
        result = original(scheduler, cohort, *args, **kwargs)
        native_policy = scheduler.is_disable_overlap_for_batch

        @wraps(native_policy)
        def policy(batch, *args, **kwargs):
            global prompt_slots, prompt_verified
            if (not prompt_verified and batch is not None
                    and batch.forward_mode.is_decode() and any(req.rid in cohort for req in batch.reqs)):
                cfg = config()
                check_prompt_rows(batch.reqs, cfg)
                if cfg.get("graph_input_proof"):
                    prompt_slots = [int(req.kv.req_pool_idx) for req in batch.reqs]
                prompt_verified = True
            return native_policy(batch, *args, **kwargs)

        scheduler.is_disable_overlap_for_batch = policy
        return result
    return install


def topk(indices, block_size, width, init_blocks, local_blocks):
    if indices.ndim != 3 or indices.shape[:2] != (1, config()["batch"]):
        return
    # The pinned sparse op is called by native backend forward_decode, before
    # any HiSparse block-to-hot-slot translation, for both B and resident D.
    layer = sys._getframe(2).f_locals["layer"].layer_id
    if ((block_size, width) != (BLOCK_SIZE, TOPK_WIDTH) or indices.shape[-1] != width
            or not (0 <= init_blocks <= width and 0 <= local_blocks <= width - init_blocks)):
        raise ValueError("teacher requires native TopK2048 with 128-token blocks and bounded forced blocks")
    geometry = (block_size, width, init_blocks, local_blocks)
    if selector_geometry.setdefault(layer, geometry) != geometry:
        raise ValueError("teacher native selection geometry changed")
    capture_topk(layer, indices)


def capture_topk(layer, indices):
    import torch

    if layer not in snapshots:
        snapshots[layer] = torch.empty_like(indices)
    if snapshots[layer].shape != indices.shape or snapshots[layer].dtype != indices.dtype:
        raise ValueError("teacher selection geometry changed for the sealed batch")
    snapshots[layer].copy_(indices)


def ordinal(batch):
    cfg = config()
    ids = tuple(batch.rids or ())
    if not batch.forward_mode.is_decode() or not set(ids).intersection(cfg["rids"]):
        return None
    if ids != tuple(cfg["rids"]) or batch.batch_size != cfg["batch"]:
        raise ValueError("teacher requires the actual sealed batch in request order")
    steps = {actual - length for actual, length in zip(batch.seq_lens.tolist(), cfg["lengths"], strict=True)}
    if len(steps) != 1 or min(steps) < 1:
        raise ValueError("teacher decode positions differ")
    return steps.pop()


def verify_prefix(batch, step, cfg):
    expected = [row[step - 1] for row in cfg["tokens"]]
    actual = batch.input_ids.reshape(-1).tolist()
    if actual != expected:
        raise ValueError("actual forward did not consume exact teacher prefixes")
    return digest_ids(actual)


def validate_graph_input_proof(proof, step, cfg, expected_slots=None):
    batch = cfg["batch"]
    if (proof.get("bucket"), proof.get("live_batch"), proof.get("live_tokens")) != (batch, batch, batch):
        raise ValueError("teacher Graph staging did not use the exact unpadded decode batch")
    expected_lengths = [n + step for n in cfg["lengths"]]
    live, staged = proof["live"], proof["staged"]
    for name in GRAPH_FIELDS:
        if (len(live[name]) != batch or len(staged[name]) != batch
                or any(type(value) is not int for row in (live[name], staged[name]) for value in row)
                or live[name] != staged[name]):
            raise ValueError(f"teacher Graph staging mismatch for {name} at D{step}")
    wanted = dict(input_ids=[row[step - 1] for row in cfg["tokens"]], seq_lens=expected_lengths,
                  seq_lens_cpu=expected_lengths, positions=[length - 1 for length in expected_lengths])
    for name, row in wanted.items():
        if staged[name] != row:
            raise ValueError(f"teacher Graph staging violates the sealed {name} at D{step}")
    slots = staged["req_pool_indices"]
    if (min(slots) < 0 or len(set(slots)) != batch or slots != proof["admitted_slots"]
            or (expected_slots is not None and slots != expected_slots)):
        raise ValueError(f"teacher Graph staging request slots differ from admitted requests at D{step}")


def graph_staging_inputs(runner, forward_batch, step, cfg, geometry):
    import torch

    size = cfg["batch"]
    proof = dict(zip(("bucket", "live_batch", "live_tokens"), geometry, strict=True), admitted_slots=prompt_slots)
    # Capture the exact registry views used by the pinned graph capture.
    # GPU copies and host reads run on the caller's forward stream.
    gpu_fields = GRAPH_FIELDS[:-1]
    views = {name: runner.buffer_registry.get_slot(name).slice_for(size, size) for name in GRAPH_FIELDS}
    live = {name: getattr(forward_batch, name) for name in GRAPH_FIELDS}
    tensors = [source[name] for source in (live, views) for name in gpu_fields]
    if any(tensor.shape != (size,) or tensor.dtype not in (torch.int32, torch.int64) for tensor in tensors):
        raise ValueError("teacher Graph staging has unexpected decode tensor shape or dtype")
    packed = torch.stack(tensors).tolist()
    for side, source, rows in (("live", live, packed[:len(gpu_fields)]),
                               ("staged", views, packed[len(gpu_fields):])):
        proof[side] = dict(zip(gpu_fields, rows, strict=True))
        cpu_lengths = source["seq_lens_cpu"]
        if cpu_lengths is None or cpu_lengths.device.type != "cpu":
            raise ValueError("teacher Graph staging lacks CPU sequence lengths")
        proof[side]["seq_lens_cpu"] = cpu_lengths.tolist()
    if prompt_slots is None:
        raise ValueError("teacher Graph staging lacks verified admitted request slots")
    validate_graph_input_proof(proof, step, cfg, prompt_slots)
    return proof


def wrap_graph_load(original):
    @wraps(original)
    def load(self, forward_batch, *args, **kwargs):
        global tail_checked
        result = original(self, forward_batch, *args, **kwargs)
        probe = active_graph_probe
        if probe is None:
            return result
        if probe["batch"] is not forward_batch or probe["seen"]:
            raise ValueError("teacher expected one Graph staging operation for the current ForwardBatch")
        cfg, step = config(), probe["step"]
        geometry = (int(self._replay_graph_key.size), self.raw_bs, self.raw_num_token)
        if geometry != (cfg["batch"],) * 3:
            raise ValueError("teacher Graph staging did not use the exact unpadded decode batch")
        if probe["save_inputs"]:
            probe["proof"] = graph_staging_inputs(self, forward_batch, step, cfg, geometry)
        if probe.get("observe_tail") or probe["check_tail"]:
            coordinator = forward_batch.hisparse_coordinator
            if coordinator is None or coordinator is not self.model_runner.hisparse_coordinator:
                raise ValueError("teacher KV tail proof lacks the live HiSparse coordinator")
        if probe.get("observe_tail"):
            from benchmarks.minimax_kv_tail_proof import observe_first_decode

            observe_first_decode(coordinator, cfg)
        if probe["check_tail"]:
            from benchmarks.minimax_kv_tail_proof import snapshot_tail

            if tail_checked != step - 2:
                raise ValueError("teacher KV tail proof did not check consecutive decode steps")
            tail = snapshot_tail(coordinator, forward_batch, step, cfg)
            if (probe["save_inputs"] and not isinstance(tail, dict)) or (not probe["save_inputs"] and tail is not None):
                raise ValueError("teacher KV tail proof did not follow the private probe snapshot contract")
            probe["tail_proof"] = tail
            tail_checked += 1
        probe["seen"] = True
        return result
    return load


def force(batch, native):
    global pending_logits, sampled
    cfg = config()
    steps = forced_steps(cfg)
    if sampled >= steps:
        return native
    step = ordinal(batch)
    if step is None:
        return native
    import torch.distributed as dist

    if step != sampled + 1 or step != forwarded or native.numel() != cfg["batch"]:
        raise ValueError("native teacher sampling lacks matching checked forward")
    rank = dist.get_rank()
    out = Path(cfg["out"])
    if cfg["arm"] == "B" or step in cfg["probes"]:
        natural = native.reshape(-1).tolist()
        if cfg["arm"] == "B":
            clean = [row[step] for row in cfg["tokens"]]
            mismatched = [row for row, (a, b) in enumerate(zip(natural, clean, strict=True)) if a != b]
            if mismatched and not clean_mismatches:
                if step in cfg["probes"]:
                    raw_name = f"{step:03}-raw-{rank}.pt"
                else:
                    if pending_logits is None or pending_logits[0] != step:
                        raise ValueError("first teacher baseline mismatch lacks pre-sampler logits")
                    _, input_sha, logits = pending_logits
                    raw_name = f"first-clean-mismatch-raw-{rank}.pt"
                    write_snapshot(out / raw_name, step, rank, input_sha, logits)
                with (out / f"first-clean-mismatch-{rank}.json").open("x") as stream:
                    json.dump(dict(step=step, rows=mismatched, raw=raw_name, native=natural), stream)
            if mismatched:
                clean_mismatches.append(dict(step=step, rows=mismatched))
        if step in cfg["probes"]:
            with (out / f"{step:03}-natural-{rank}.json").open("x") as stream:
                json.dump(natural, stream)
    pending_logits = None
    sampled = step
    if sampled == steps:
        receipt = dict(rank=rank, forwards=forwarded, samples=sampled,
                       prompt_verified=prompt_verified, clean_mismatches=clean_mismatches)
        if cfg.get("kv_tail_proof"):
            if tail_checked != sampled - 1:
                raise ValueError("teacher terminal lacks complete KV tail proof coverage")
            receipt["kv_tail_checked_steps"] = tail_checked
        with (out / f"terminal-{rank}.json").open("x") as stream:
            json.dump(receipt, stream)
    return native.new_tensor([row[step] for row in cfg["tokens"]]).reshape_as(native)


def write_snapshot(path, step, rank, input_sha, logits, graph_input=None, kv_tail=None):
    import torch

    blocks = torch.stack([snapshots[i][0] for i in range(LAYERS)]).cpu()
    if (blocks == SENTINEL).any():
        raise ValueError("Graph did not update every logical selection buffer")
    logits = logits.detach().cpu().contiguous()
    if not logits.isfinite().all():
        raise ValueError("teacher full-vocabulary logits contain nonfinite values")
    data = dict(step=step, rank=rank, blocks=blocks, input_sha256=input_sha,
                selector_geometry=[selector_geometry[i] for i in range(LAYERS)],
                logits_sha256=sha256(logits.view(torch.uint8).numpy().tobytes()).hexdigest(),
                logits_dtype=str(logits.dtype), vocab_size=logits.shape[1])
    if rank == 0:
        data["logits"] = logits
    if graph_input is not None:
        data["graph_input"] = graph_input
    if kv_tail is not None:
        data["kv_tail_proof"] = kv_tail
    with path.open("xb") as stream:
        torch.save(data, stream)


def watch(original):
    @wraps(original)
    def forward(self, batch, *args, **kwargs):
        global active_graph_probe, forwarded, pending_logits
        cfg = config()
        if forwarded >= forced_steps(cfg):
            return original(self, batch, *args, **kwargs)
        step = ordinal(batch)
        if step is None:
            return original(self, batch, *args, **kwargs)
        if not prompt_verified or step != forwarded + 1:
            raise ValueError("missing verified P prompt or contiguous teacher forward")
        input_sha = verify_prefix(batch, step, cfg)
        probe = step in cfg["probes"]
        may_be_first_mismatch = cfg["arm"] == "B" and not clean_mismatches
        if probe or may_be_first_mismatch:
            for tensor in snapshots.values():
                tensor.fill_(SENTINEL)
        save_inputs = probe and cfg.get("graph_input_proof", False)
        observe_tail = step == 1 and cfg.get("kv_tail_proof", False)
        check_tail = step >= 2 and cfg.get("kv_tail_proof", False)
        graph_probe = (dict(batch=batch, step=step, save_inputs=save_inputs, observe_tail=observe_tail,
                            check_tail=check_tail, seen=False, proof=None, tail_proof=None)
                       if save_inputs or observe_tail or check_tail else None)
        if active_graph_probe is not None:
            raise ValueError("nested teacher Graph staging probe")
        active_graph_probe = graph_probe
        try:
            result = original(self, batch, *args, **kwargs)
        finally:
            active_graph_probe = None
        if graph_probe is not None and not graph_probe["seen"]:
            raise ValueError("teacher did not observe actual decode Graph staging")
        import torch.distributed as dist

        if not result.can_run_graph or sorted(snapshots) != list(range(LAYERS)) or dist.get_world_size() != validate_tp(cfg):
            raise ValueError("teacher lacks native Graph, expected TP world, or complete sparse layer coverage")
        forwarded = step
        if not probe and not may_be_first_mismatch:
            return result
        logits = result.logits_output.next_token_logits
        if logits is None or logits.shape != (cfg["batch"], self.model_config.vocab_size):
            raise ValueError("teacher requires full-vocabulary logits")
        rank = dist.get_rank()
        if probe:
            write_snapshot(Path(cfg["out"]) / f"{step:03}-raw-{rank}.pt", step, rank, input_sha, logits,
                           graph_probe["proof"] if graph_probe is not None else None,
                           graph_probe["tail_proof"] if graph_probe is not None else None)
        else:
            # Only retain one candidate on device. Sampling may modify the
            # backing logits in-place; a first off-probe mismatch needs the
            # original full logits from this exact forward.
            pending_logits = (step, input_sha, logits.detach().clone())
        return result
    return forward


def instrument(name, source, filename):
    expected = GRAPH_SHA256 if name == GRAPH else PINS[name]
    if sha256(source).hexdigest() != expected:
        raise ValueError(f"unexpected pinned SGLang teacher source {name}")
    code = source.decode()
    if name == GRAPH:
        suffix = ("\nfrom benchmarks.minimax_tp4_teacher_worker import wrap_graph_load\n"
                  "DecodeCudaGraphRunner.load_batch = wrap_graph_load(DecodeCudaGraphRunner.load_batch)\n")
        return compile(code + suffix, filename, "exec")
    if name == OPS:
        anchor = "        if topk_out is not None:"
        prefix = "        _mm_teacher_topk(topk_idx, block_size_k, topk, init_blocks, local_blocks)\n"
        suffix = "\nfrom benchmarks.minimax_tp4_teacher_worker import topk as _mm_teacher_topk\n"
    else:
        anchor = "        if observer_state is not None:\n            logits_output.auxiliary_device_output"
        prefix = "        next_token_ids = _mm_teacher_force(forward_batch, next_token_ids)\n"
        suffix = ("\nfrom benchmarks.minimax_tp4_teacher_worker import force as _mm_teacher_force, watch\n"
                  "ModelRunner.forward = watch(ModelRunner.forward)\n")
    if code.count(anchor) != 1:
        raise ValueError(f"ambiguous SGLang teacher hook {name}")
    return compile(code.replace(anchor, prefix + anchor) + suffix, filename, "exec")


def enable():
    from benchmarks import minimax_steady_window

    targets = set(PINS)
    if config().get("graph_input_proof"):
        if GRAPH in sys.modules:
            raise RuntimeError("decode Graph runner imported before teacher staging observer")
        targets.add(GRAPH)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in targets:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.origin is None:
                raise ImportError(fullname)

            class Loader(importlib.machinery.SourceFileLoader):
                def exec_module(self, module):
                    exec(instrument(fullname, Path(spec.origin).read_bytes(), spec.origin), module.__dict__)

            spec.loader = Loader(fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, Finder())
    minimax_steady_window.install = wrap_observer(minimax_steady_window.install)
