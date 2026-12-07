"""Private diagnostic hooks for paired MiniMax TP8 teacher forcing. Never load in clean runs."""

import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

MR = "sglang.srt.model_executor.model_runner"
OPS = "sglang.srt.layers.attention.minimax_sparse_ops.minimax_sparse"
PINS = {
    MR: "c3e8e4cab00b8d6a4303c8332ff5e2fea4618c57000aa2c9b4b78b42eeaab6a7",
    OPS: "ed3386669a46a6a3a9478c37a8ff73841f60540fb970540f491a63347419a65f",
}
buffers = {}
counter = 0
sampled = 0
previous_native = None


@functools.lru_cache(maxsize=1)
def config():
    return json.loads(Path(os.environ["MM_TEACHER_CONFIG"]).read_bytes())


def instrument(name, raw, filename=None):
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("unexpected MiniMax teacher diagnostic source " + name)
    src = raw.decode()
    if name == OPS:
        anchor = "        if topk_out is not None:"
        new = "        _mm_topk(topk_idx)\n" + anchor
        suffix = (
            "\nfrom benchmarks.minimax_tp8_teacher_worker import topk as _mm_topk\n"
        )
    else:
        anchor = "        if observer_state is not None:\n            logits_output.auxiliary_device_output"
        new = (
            "        next_token_ids = _mm_force(forward_batch, next_token_ids)\n"
            + anchor
        )
        suffix = "\nfrom benchmarks.minimax_tp8_teacher_worker import force as _mm_force, watch\nModelRunner.forward = watch(ModelRunner.forward)\n"
    if src.count(anchor) != 1:
        raise ValueError("ambiguous kernel or sampling hook")
    return compile(src.replace(anchor, new) + suffix, filename or name, "exec")


def enable():
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in PINS:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if not spec or not spec.origin:
                raise ImportError(fullname)

            class Loader(importlib.machinery.SourceFileLoader):
                def exec_module(self, module):
                    exec(
                        instrument(
                            fullname, Path(spec.origin).read_bytes(), spec.origin
                        ),
                        module.__dict__,
                    )

            spec.loader = Loader(fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, Finder())


def topk(indices):
    # Caller is pinned minimax_sparse_decode; its caller is native forward_decode.
    if indices.ndim != 3 or indices.shape[:2] != (1, 8):
        return
    layer = sys._getframe(2).f_locals["layer"].layer_id
    import torch

    if layer not in buffers:
        buffers[layer] = torch.empty_like(indices)
    buffers[layer].copy_(indices)


def ordinal(b):
    cfg = config()
    ids = tuple(b.rids or ())
    if not b.forward_mode.is_decode() or not set(ids).intersection(cfg["rids"]):
        return None
    if ids != tuple(cfg["rids"]) or b.batch_size != 8:
        raise ValueError("teacher requires actual ordered B8")
    steps = {s - n for s, n in zip(b.seq_lens.tolist(), cfg["lengths"], strict=True)}
    if len(steps) != 1 or not 1 <= min(steps) <= 513:
        raise ValueError("teacher decode positions differ")
    return steps.pop()


def force(b, native):
    step = ordinal(b)
    if step is None or step == 513:
        return native
    global sampled, previous_native
    import torch.distributed as dist

    cfg = config()
    if step != sampled + 1:
        raise ValueError("native sampler received a duplicate or missed ordinal")
    sampled = step
    rank = dist.get_rank()
    path = Path(cfg["out"]) / f"{step:03}-natural-{rank}.json"
    if step in cfg.get("probes", range(1, 513)):
        with path.open("x") as f:
            json.dump(native.reshape(-1).tolist(), f)
    if step == 512:
        if counter != 512:
            raise ValueError("final sample lacks verified real forward")
        with (path.parent / f"terminal-{rank}.json").open("x") as f:
            json.dump(dict(rank=rank, forwards=counter, samples=sampled), f)
    if cfg.get("passive"):
        previous_native = native.detach().clone()
        return native
    return native.new_tensor([row[step] for row in cfg["tokens"]]).reshape_as(native)


def watch(original):
    @functools.wraps(original)
    def forward(self, forward_batch, *args, **kwargs):
        global counter
        b = forward_batch
        step = ordinal(b)
        if step is None or step == 513:
            return original(self, b, *args, **kwargs)
        cfg = config()
        if step != counter + 1:
            raise ValueError("forward skipped exact teacher prefixes")
        actual = b.input_ids.reshape(-1).tolist()
        if cfg.get("passive"):
            # The fixed native gate checks step one against the original sampled P
            # token on every rank. Verify all later inputs against the live sampler.
            expected = previous_native.reshape(-1).tolist() if step > 1 else actual
        else:
            expected = [row[step - 1] for row in cfg["tokens"]]
        if actual != expected:
            raise ValueError("forward did not consume exact teacher prefixes")
        probe = step in cfg.get("probes", range(1, 513))
        if probe:
            for buf in buffers.values():
                buf.fill_(-2147483648)
        result = original(self, b, *args, **kwargs)
        import torch
        import torch.distributed as dist

        if (
            not result.can_run_graph
            or sorted(buffers) != list(range(60))
            or dist.get_world_size() != 8
        ):
            raise ValueError("missing native graph, TP rank, or sparse layer")
        counter = step
        if not probe:
            return result
        rank = dist.get_rank()
        out = Path(cfg["out"])
        # Snapshot before returning control to overlap scheduling and before sampling.
        data = {
            "step": step,
            "rank": rank,
            "blocks": torch.stack([buffers[i][0] for i in range(60)]).cpu(),
        }
        if (data["blocks"] == -2147483648).any():
            raise ValueError(
                "captured graph did not write every actual layer selection"
            )
        logits = result.logits_output.next_token_logits
        if logits is None:
            raise ValueError("model omitted full-vocabulary logits")
        if (
            logits.shape != (8, self.model_config.vocab_size)
            or not logits.isfinite().all()
        ):
            raise ValueError("incomplete or nonfinite model vocabulary logits")
        host_logits = logits.detach().cpu().contiguous()
        data["logits_sha256"] = hashlib.sha256(
            host_logits.view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        data["logits_dtype"] = str(host_logits.dtype)
        if rank == 0:
            data["logits"] = host_logits
        with (out / f"{step:03}-raw-{rank}.pt").open("xb") as f:
            torch.save(data, f)
        counter = step
        return result

    return forward
