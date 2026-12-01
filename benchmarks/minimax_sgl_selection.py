"""Capture logical MiniMax selections on the unmodified HiSparse swap route."""

import hashlib
import json
import os
from pathlib import Path

ENV = "MM_SGL_NATIVE_SELECTION"
STEPS = (1, 33, 96)
TARGETS = ("8d6126f5d52805641d4c8d27", "1d026820d90f3e96fec6d7cb",
           "aeefa8f98455c37a93c88938", "1736b4d1560b8093c438cc65")
_banks = {}


def enabled():
    return os.environ.get(ENV) == "1"


def install():
    from sglang.srt.layers.attention.minimax_sparse_backend import MiniMaxSparseAttnBackend

    original = MiniMaxSparseAttnBackend._hisparse_swap_in_blocks

    def swap(self, forward_batch, topk_idx, layer_id):
        # Indices are logical here, immediately before stock HiSparse translation.
        if topk_idx.ndim != 3 or topk_idx.shape[0] != 1:
            raise ValueError("expected one local MiniMax selection head on TP4")
        capture(layer_id, topk_idx[0], forward_batch.seq_lens, forward_batch.req_pool_indices)
        return original(self, forward_batch, topk_idx, layer_id)

    MiniMaxSparseAttnBackend._hisparse_swap_in_blocks = swap


def capture(layer, blocks, lens, slots):
    import torch

    if blocks.ndim != 2 or lens.shape != slots.shape or lens.shape != blocks.shape[:1]:
        raise ValueError("unexpected MiniMax selection geometry")
    bank = _banks.setdefault(len(lens), {})
    if layer not in bank:
        bank[layer] = tuple(torch.empty_like(value) for value in (blocks, lens, slots))
    for destination, value in zip(bank[layer], (blocks, lens, slots), strict=True):
        destination.copy_(value)


def export(dest, rank, step, batch, requests):
    import numpy as np

    bank = _banks[batch.batch_size]
    if len(bank) != 60:
        raise ValueError(f"expected 60 stock MiniMax swap layers, got {len(bank)}")
    lens = batch.seq_lens.cpu().numpy()
    slots = batch.req_pool_indices.cpu().numpy()
    rids = list(batch.rids)
    expected = [len(requests[rid].origin_input_ids) + step for rid in rids]
    expected_slots = [requests[rid].kv.req_pool_idx for rid in rids]
    if lens.tolist() != expected or slots.tolist() != expected_slots or len(set(slots)) != len(rids):
        raise ValueError("selection snapshot request mapping disagrees with imports")
    hashes = [hashlib.sha256(json.dumps(list(requests[rid].origin_input_ids), separators=(",", ":")).encode()).hexdigest()
              for rid in rids]
    raw = {"seq_lens": lens, "slots": slots, "rids": np.array(rids), "input_sha": np.array(hashes)}
    for layer, (blocks, layer_lens, layer_slots) in sorted(bank.items()):
        if not np.array_equal(layer_lens.cpu().numpy(), lens) or not np.array_equal(layer_slots.cpu().numpy(), slots):
            raise ValueError(f"stale CUDA Graph selection snapshot at layer {layer}")
        raw[f"layer-{layer}-logical"] = blocks.cpu().numpy()
    private = Path(dest) / "private-native-selection"
    private.mkdir(mode=0o700, exist_ok=True)
    with (private / f"rank-{rank}-d-{step}.npz").open("xb") as handle:
        np.savez_compressed(handle, **raw)


def analyze(events, entries=None, targets=TARGETS):
    import numpy as np

    rows = []
    expected = {entry["rid"]: entry["input_sha"] for entry in entries} if entries is not None else None
    for step in STEPS:
        captures = [np.load(Path(events) / "private-native-selection" / f"rank-{rank}-d-{step}.npz")
                    for rank in range(4)]
        try:
            layers = sorted(key for key in captures[0].files if key.endswith("-logical"))
            mappings = []
            for snapshot in captures:
                if len(layers) != 60 or set(snapshot.files) != set(captures[0].files):
                    raise ValueError("inconsistent sparse layer coverage")
                rids, hashes = snapshot["rids"].tolist(), snapshot["input_sha"].tolist()
                actual = dict(zip(rids, hashes, strict=True))
                if len(actual) != 31 or len(set(hashes)) != 31:
                    raise ValueError("expected 31 unique sealed requests")
                if expected is None:
                    expected = actual
                if actual != expected:
                    raise ValueError("actual imported inputs differ from sealed wave")
                mappings.append({value[:24]: (index, rid) for index, (rid, value) in enumerate(zip(rids, hashes))})
            for target in targets:
                selections, positions, lengths = [], [], []
                for snapshot, mapping in zip(captures, mappings, strict=True):
                    if target not in mapping:
                        raise ValueError(f"target input {target} missing from imported wave")
                    position, rid = mapping[target]
                    positions.append(position)
                    lengths.append(int(snapshot["seq_lens"][position]))
                    selections.append([frozenset(int(v) for v in snapshot[layer][position] if v >= 0)
                                       for layer in layers])
                if len(set(lengths)) != 1:
                    raise ValueError("rank disagreement in target sequence length")
                if any(not selection for rank in selections for selection in rank):
                    raise ValueError("empty selection in diagnostic target")
                rows.append(dict(step=step, packed_positions_per_rank=positions, seq_len=lengths[0],
                                 rid=rid, input_tag="tp4-" + target,
                                 layer_count=len(layers), rank_count=len(selections),
                                 distinct_sets_per_rank=[len(set(rank)) for rank in selections],
                                 layers_with_rank_disagreement=sum(len(set(values)) > 1 for values in zip(*selections)),
                                 distinct_sets_all_layers_ranks=len(set().union(*selections))))
        finally:
            for snapshot in captures:
                snapshot.close()
    return rows
