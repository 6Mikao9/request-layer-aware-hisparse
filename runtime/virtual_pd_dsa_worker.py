"""Pinned scheduler callbacks for sequential, same-TP GLM DSA file transfer."""
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

from .virtual_pd_dsa import _identity, export_prefill, import_preallocated, import_resident


def _publish(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as file:
        json.dump(obj, file)
        temp = file.name
    try:
        os.link(temp, path)
    finally:
        os.unlink(temp)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _agree(records):
    errors = [r["error"] for r in records if "error" in r]
    if errors:
        raise RuntimeError(f"DSA file transfer failed: {errors}")
    anchor = records[0]["identity"]
    for rank, record in enumerate(records):
        identity = record["identity"]
        if identity[2] != rank or identity[3] != len(records) or identity[:2] + identity[3:] != anchor[:2] + anchor[3:]:
            raise ValueError("TP shards disagree on request, prompt, checkpoint, or first token")
    return records


def _collect(group, local, size):
    records = [None] * size
    if size == 1:
        records[0] = local
    else:
        dist.all_gather_object(records, local, group=group)
    return _agree(records)


def _transfer(scheduler, req, *, receiver=None, slot=None, codec=None):
    from sglang.srt.disaggregation.prefill import get_parallel
    parallel = get_parallel()
    size, rank = parallel.tp_size, parallel.tp_rank
    root = Path(os.environ["GLM_DSA_HANDOFF_ROOT"])
    revision = os.environ["GLM_DSA_HANDOFF_REVISION"]
    key = hashlib.sha256(req.rid.encode()).hexdigest()
    path = root / f"{key}.{rank}.pt"
    manifest = root / f"{key}.json"
    try:
        if (parallel.pp_size != 1 or parallel.dp_size != 1 or parallel.dcp_size != 1
                or not scheduler.spec_algorithm.is_none() or scheduler.kv_checksum_computer is not None
                or req.bootstrap_host != "2.2.2.2" or req.return_logprob or req.return_sampling_mask
                or getattr(req, "multimodal_inputs", None) is not None):
            raise ValueError("requires basic text, fake bootstrap, DP/PP/DCP=1, native checksum off")
        if receiver is None:
            if len(req.output_ids) != 1 or req.extend_end < len(req.origin_input_ids):
                raise ValueError("incomplete or replayed prefill")
            token = int(req.output_ids[0])
            if codec is not None:
                codec(scheduler, req, path, _identity(req, revision, rank, size, token), load=False)
            else:
                export_prefill(path, scheduler.token_to_kv_pool_allocator.get_kvcache(),
                               scheduler.req_to_token_pool, req, model_revision=revision,
                               rank=rank, tp_size=size, first_token=token)
            cached = [int(v) for v in (req.cached_tokens, req.cached_tokens_device,
                                        req.cached_tokens_host, req.cached_tokens_storage)]
        else:
            records = _agree(json.loads(manifest.read_text()))
            if len(records) != size:
                raise ValueError("producer TP size mismatch")
            record = records[rank]
            token = record["identity"][-1]
            cached = record["cached"]
            if record["identity"] != list(_identity(req, revision, rank, size, token)) or len(cached) != 4:
                raise ValueError("manifest request identity mismatch")
        digest = _digest(path)
        if receiver is not None:
            if digest != record["sha256"]:
                raise ValueError("producer shard checksum mismatch")
            kwargs = dict(model_revision=revision, rank=rank, tp_size=size, first_token=token)
            if codec is not None:
                codec(scheduler, req, path, _identity(req, revision, rank, size, token), load=True)
            elif scheduler.hisparse_coordinator is None:
                verified=import_resident(path, scheduler.token_to_kv_pool_allocator.get_kvcache(),
                                scheduler.req_to_token_pool, req, **kwargs)
            else:
                verified=import_preallocated(path, scheduler.hisparse_coordinator, req, **kwargs)
            receiver.output_ids[slot][0] = token
            receiver.cached_tokens[slot].zero_()
            receiver.cached_tokens[slot][:4] = torch.tensor(cached, device=receiver.cached_tokens.device)
        if receiver is not None and codec is None and os.environ.get("GLM51_PD_WAVE"):
            receipt=Path(os.environ["GLM51_PD_RECEIPTS"])/f"{key}.{rank}.json"
            _publish(receipt,dict(rank=rank,rid=req.rid,token=token,shard=digest,**verified))
        local = dict(identity=list(_identity(req, revision, rank, size, token)), cached=cached, sha256=digest)
    except Exception as exc:
        local = dict(error=f"rank {rank}: {exc}")
    records = _collect(scheduler.tp_cpu_group, local, size)
    if receiver is None:
        try:
            if rank == 0:
                _publish(manifest, records)
        except OSError as exc:
            local = dict(error=f'manifest publication: {exc}')
        _collect(scheduler.tp_cpu_group, local, size)
    return token


def install_prefill(module, codec=None):
    options = {} if codec is None else dict(codec=codec)
    cls = module.SchedulerDisaggregationPrefillMixin
    original = cls.send_kv_chunk

    def send(self, req, last_chunk=False, end_idx=None):
        if last_chunk and not module.is_health_check_req(req):
            _transfer(self, req, **options)
        return original(self, req, last_chunk=last_chunk, end_idx=end_idx)

    cls.send_kv_chunk = send


def install_decode(module, codec=None):
    options = {} if codec is None else dict(codec=codec)
    cls = module.DecodeTransferQueue
    original = cls._commit_transfer_to_req
    stock_token = module._generate_fake_prefill_handoff_output_id
    restored = ContextVar("glm_dsa_restored_token", default=None)

    def handoff_token(req):
        state = restored.get()
        if state is None:
            return stock_token(req)
        owner, token = state
        if req is not owner:
            raise ValueError("restored handoff token belongs to another request")
        return token

    def commit(self, dreq):
        if module.is_health_check_req(dreq.req):
            return original(self, dreq)
        if dreq.is_rebootstrap or dreq.metadata_buffer_index < 0:
            raise ValueError("DSA file replay requires a new preallocated request")
        token = _transfer(self.scheduler, dreq.req, receiver=self.metadata_buffers, slot=dreq.metadata_buffer_index, **options)
        handle = restored.set((dreq.req, token))
        try:
            return original(self, dreq)
        finally:
            restored.reset(handle)

    module._generate_fake_prefill_handoff_output_id = handoff_token
    cls._commit_transfer_to_req = commit
