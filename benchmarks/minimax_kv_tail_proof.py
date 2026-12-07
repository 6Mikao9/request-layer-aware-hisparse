"""Private diagnostic witness for the previous decode token's GPU-to-host backup.

Called after ModelRunner's backup fence and Graph input staging, before replay.
This deliberately synchronizes diagnostic execution; it must never be timed as
clean performance. It checks transport against that run's actual GPU source,
not equality of derived KV between independently computed runs.
"""

from pathlib import Path
from hashlib import sha256
import json
import sys

_placement = None
_journals = {}
LAYERS = 60
HEAD_DIM = 128


def source_shape(batch):
    return 2, LAYERS, batch, 1, HEAD_DIM


def _journal_source(source, proof, cfg):
    """Keep each generated-token source so later localization needs no rerun."""
    import torch

    key = (str(Path(cfg["out"]).resolve()), proof["rank"])
    root = Path(key[0])
    data_path = root / f"tail-sources-{key[1]}.bin"
    meta_path = root / f"tail-sources-{key[1]}.jsonl"
    previous, offset = _journals.get(key, (1, 0))
    if proof["step"] != previous + 1:
        raise ValueError("tail source journal does not cover consecutive decode steps")
    payload = source.contiguous().view(torch.uint8).numpy().tobytes()
    record = dict(step=proof["step"], rank=proof["rank"], offset=offset, nbytes=len(payload),
                  shape=list(source.shape), dtype=str(source.dtype), sha256=sha256(payload).hexdigest(),
                  modes=proof["modes"], checked_layers=proof["checked_layers"],
                  records=proof["records"].tolist(), request_slots=proof["request_slots"].tolist(),
                  host_indices=proof["host_indices"].tolist(), host_equals_own_source=True,
                  resident_host_not_compared=True)
    # Files are private diagnostic artifacts. Exclusive first creation preserves
    # previous attempts; a failed/partial append never gets a completion receipt.
    with data_path.open("xb" if previous == 1 else "ab") as stream:
        if stream.tell() != offset:
            raise ValueError("tail source journal byte offset changed")
        stream.write(payload)
    with meta_path.open("x" if previous == 1 else "a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    _journals[key] = proof["step"], offset + len(payload)


def expected_previous_records(lengths, step):
    if type(step) is not int or step < 2 or not lengths or any(
        type(n) is not int or n <= 0 for n in lengths
    ):
        raise ValueError("tail proof needs a real previous decode token")
    return [n + step - 2 for n in lengths]


def checked_layers_for(modes, arm):
    if (not isinstance(modes, list) or len(modes) != LAYERS
            or any(type(mode) is not int or mode not in (0, 1) for mode in modes)
            or (arm == "B" and 1 in modes)):
        raise ValueError("invalid KV tail layer modes")
    return [layer for layer, mode in enumerate(modes) if mode == 0]


def _layer_state(c, arm):
    module = sys.modules.get("runtime.elastic_device")
    state = getattr(module, "_STATE", None)
    rt = state.get("runtime") if state is not None else None
    if rt is None:
        if arm != "B" or c.mem_pool_device.start_layer != 0:
            raise ValueError("tail proof cannot identify the native B main pool")
        return None, [0] * LAYERS
    kv = rt.kv
    if arm != "D" or kv.c is not c or kv.rows.kind != "mha" or kv.layers != tuple(range(LAYERS)):
        raise ValueError("tail proof requires the same steady MiniMax coordinator")
    modes = list(kv.mode)
    checked_layers_for(modes, arm)
    if list(kv.written) != modes:
        raise ValueError("tail proof cannot infer a transitioning previous source")
    return kv, modes


def observe_first_decode(coordinator, cfg):
    """Bind placement before the D1 replay actually writes the first tail."""
    global _placement

    if _placement is not None:
        raise ValueError("tail proof already observed first decode placement")
    _, modes = _layer_state(coordinator, cfg["arm"])
    _placement = tuple(modes)


def validate_source_journal(root, rank, cfg, steps):
    """Stream-verify every private source row chunk and retain probe metadata only."""
    root = Path(root)
    data_path = root / f"tail-sources-{rank}.bin"
    meta_path = root / f"tail-sources-{rank}.jsonl"
    if not data_path.is_file() or not meta_path.is_file():
        raise ValueError(f"missing private KV tail source journal for rank {rank}")
    batch = cfg["batch"]
    shape = source_shape(batch)
    size = 2 * 2 * LAYERS * batch * HEAD_DIM  # BF16 K and V.
    probes = set(cfg["probes"])
    selected = {}
    placement, slots = None, None
    with data_path.open("rb") as data, meta_path.open(encoding="utf-8") as meta:
        for step in range(2, steps + 1):
            offset = (step - 2) * size
            line = meta.readline()
            if not line:
                raise ValueError(f"incomplete KV tail source journal rank {rank} at D{step}")
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"invalid KV tail source journal record for rank {rank} at D{step}")
            coordinates = (record.get("step"), record.get("rank"), record.get("offset"), record.get("nbytes"))
            if (any(type(value) is not int for value in coordinates) or coordinates != (step, rank, offset, size)
                    or record.get("shape") != list(shape) or record.get("dtype") != "torch.bfloat16"
                    or record.get("records") != expected_previous_records(cfg["lengths"], step)
                    or record.get("host_equals_own_source") is not True
                    or record.get("resident_host_not_compared") is not True):
                raise ValueError(f"invalid KV tail source journal coordinates for rank {rank} at D{step}")
            modes = record.get("modes")
            if record.get("checked_layers") != checked_layers_for(modes, cfg["arm"]) or (
                    placement is not None and placement != modes):
                raise ValueError(f"invalid KV tail source journal placement for rank {rank} at D{step}")
            placement = modes
            for name in ("request_slots", "host_indices"):
                ids = record.get(name)
                if (not isinstance(ids, list) or len(ids) != batch
                        or any(type(value) is not int or value < 0 for value in ids) or len(set(ids)) != batch):
                    raise ValueError(f"invalid KV tail source journal {name} for rank {rank} at D{step}")
            if slots is not None and record["request_slots"] != slots:
                raise ValueError(f"KV tail source journal request slots changed for rank {rank} at D{step}")
            slots = record["request_slots"]
            payload = data.read(size)
            if len(payload) != size or sha256(payload).hexdigest() != record.get("sha256"):
                raise ValueError(f"invalid KV tail source journal payload for rank {rank} at D{step}")
            if step in probes:
                selected[step] = record
        if meta.readline() or data.read(1):
            raise ValueError(f"KV tail source journal has trailing data for rank {rank}")
    return selected


def snapshot_tail(coordinator, live_batch, step, cfg):
    import torch
    import torch.distributed as dist

    c = coordinator
    if not cfg.get("kv_tail_proof") or not cfg.get("graph_input_proof"):
        raise ValueError("tail proof must be explicitly enabled with Graph input proof")
    if not c.is_m3_hisparse or c.compress_ratio != 1 or torch.cuda.is_current_stream_capturing():
        raise ValueError("tail proof requires actual MiniMax decode outside Graph capture")
    if c._has_pending_backup:
        raise ValueError("tail proof ran before ModelRunner installed the backup fence")
    slots = live_batch.req_pool_indices.to(dtype=torch.int64)
    records = live_batch.seq_lens.to(dtype=torch.int64) - 2
    if slots.shape != (cfg["batch"],) or records.shape != slots.shape:
        raise ValueError("tail proof does not cover the actual sealed batch")
    slots_cpu, records_cpu = slots.cpu(), records.cpu()
    if records_cpu.tolist() != expected_previous_records(cfg["lengths"], step):
        raise ValueError("previous-token source positions differ from the sealed prefix")
    if int(records_cpu.min()) < c.device_buffer_size:
        raise ValueError("tail proof requires already allocated reserved rows for long requests")
    allocated = c.req_to_host_pool_allocated_len
    if allocated.device.type != "cpu" or any(
        not (0 <= slot < len(allocated) and 0 <= row < int(allocated[slot]) <= c.req_to_host_pool.shape[1])
        for slot, row in zip(slots_cpu.tolist(), records_cpu.tolist(), strict=True)
    ):
        raise ValueError("previous-token host rows are not allocated")
    host_indices = c.req_to_host_pool[slots, records].to(dtype=torch.int64).cpu()
    host_parts = (c.mem_pool_host.k_buffer, c.mem_pool_host.v_buffer)
    if any(len(part) != LAYERS for part in host_parts) or any(
        int(host_indices.min()) < 0 or int(host_indices.max()) >= plane.shape[0]
        for part in host_parts for plane in part
    ):
        raise ValueError("tail proof host mapping is outside the 60-layer pool")

    kv, modes = _layer_state(c, cfg["arm"])
    if _placement is None or _placement != tuple(modes):
        raise ValueError("tail proof is scoped to steady placement from D1; observed a transition or missing D1")
    hot = c.req_to_device_buffer[slots, records.clamp(max=c.device_buffer_size)].long()
    if kv is None:
        device_parts = (c.mem_pool_device.k_buffer, c.mem_pool_device.v_buffer)
        source_rows = [hot] * LAYERS
    else:
        device_parts = (kv.rows.k, kv.rows.v)
        logical = c.req_to_token_pool.req_to_token[slots, records].long()
        source_rows = [hot if mode == 0 else logical + kv.hot_offset[i]
                       for i, mode in enumerate(modes)]
    if any(len(part) != LAYERS for part in device_parts):
        raise ValueError("tail proof device pool does not cover all 60 layers")

    # All reads are enqueued on the fenced producer stream before this step
    # overwrites its reserved tail. One D2H completion also makes the preceding
    # backup event CPU-visible before inspecting pinned host memory.
    source = torch.stack([
        torch.stack([plane.index_select(0, rows) for plane, rows in zip(part, source_rows, strict=True)])
        for part in device_parts
    ]).cpu()
    if source.dtype != torch.bfloat16 or source.shape != source_shape(cfg["batch"]):
        raise ValueError("tail proof requires BF16 main K and V rows")
    checked_layers = checked_layers_for(modes, cfg["arm"])
    backed = torch.stack([
        torch.stack([part[i].index_select(0, host_indices) for i in checked_layers])
        for part in host_parts
    ]) if checked_layers else source[:, :0].clone()
    checked_source = source[:, checked_layers].contiguous()
    if backed.dtype != torch.bfloat16 or backed.shape != checked_source.shape:
        raise ValueError("tail proof host rows differ from BF16 device K/V geometry")
    equality = (checked_source.view(torch.uint8) == backed.contiguous().view(torch.uint8)).reshape(
        2, len(checked_layers), cfg["batch"], -1
    ).all(dim=-1) if checked_layers else torch.ones((2, 0, cfg["batch"]), dtype=torch.bool)
    rank = dist.get_rank()
    proof = dict(schema="minimax-previous-token-backup-v1", step=step, rank=rank,
                 timing_qualified=False, records=records_cpu, request_slots=slots_cpu,
                 host_indices=host_indices, modes=modes, checked_layers=checked_layers,
                 source=source, backed=backed, byte_equal=equality,
                 resident_host_not_compared=True)
    if not bool(equality.all()):
        path = Path(cfg["out"]) / f"tail-backup-failure-{step:03}-{rank}.pt"
        with path.open("xb") as stream:
            torch.save(proof, stream)
        raise ValueError("previous-token pinned host KV differs from its actual GPU source")
    _journal_source(source, proof, cfg)
    return proof if step in cfg["probes"] else None
