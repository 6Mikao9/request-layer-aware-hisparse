"""Graph-internal MiniMax Triton indexer numerics, for diagnostics only."""

from functools import wraps
from hashlib import sha256
import os
import re

import numpy as np

ENV = "VLLM_MINIMAX_INDEXER_NUMERIC_AUDIT"


def _stats(values):
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    distinct_values, counts = np.unique(finite, return_counts=True)
    return dict(count=values.size, finite=finite.size, nan=int(np.isnan(values).sum()),
                posinf=int(np.isposinf(values).sum()), neginf=int(np.isneginf(values).sum()),
                min=float(finite.min()) if finite.size else None,
                max=float(finite.max()) if finite.size else None,
                finite_l2=float(np.linalg.norm(finite)) if finite.size else None,
                distinct=len(distinct_values), largest_finite_tie=int(counts.max()) if counts.size else 0)


def _tensor_layout(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()), dtype=str(tensor.dtype),
                data_ptr=tensor.data_ptr(), storage_offset=tensor.storage_offset())


def summarize(query, score, lengths, selected, *, actual_batch, init_blocks,
              local_blocks, block_size=128):
    """Input layouts are query [q,h,d], score and selections [h,q,width]."""
    if not 0 < actual_batch <= min(query.shape[0], score.shape[1],
                                  selected.shape[1], len(lengths)):
        raise ValueError("invalid actual batch for indexer snapshot")
    records = []
    for row in range(actual_batch):
        visible = (int(lengths[row]) + block_size - 1) // block_size
        if not 0 < visible <= score.shape[2]:
            raise ValueError("active visible score range exceeds snapshot")
        start = min(visible, init_blocks)
        stop = max(start, visible - local_blocks)
        logical = selected[:, row]
        signature = tuple(tuple(sorted(int(v) for v in head if 0 <= v < visible))
                          for head in logical)
        records.append(dict(
            row=row, visible_blocks=visible, forced_blocks=visible - (stop - start),
            query=_stats(query[row]), nonforced_score=_stats(score[:, row, start:stop]),
            valid_selected=int(((logical >= 0) & (logical < visible)).sum()),
            invalid_selected=int(((logical < -1) | (logical >= visible)).sum()),
            selected_distinct=sum(len(set(head[(head >= 0) & (head < visible)]))
                                  for head in logical),
            selection_sha256=sha256(repr(signature).encode("ascii")).hexdigest(),
        ))
    return records


def aggregate_selections(records_by_layer):
    """For one rank and one forward, report equality without exporting positions."""
    if not records_by_layer:
        return []
    order = tuple(records_by_layer.values())
    if len({len(rows) for rows in order}) != 1:
        raise ValueError("layer snapshots disagree on active batch")
    return [dict(row=i, layers=len(rows), distinct_layer_selections=len({
        record["selection_sha256"] for record in rows
    })) for i, rows in enumerate(zip(*order))]


class IndexerAudit:
    def __init__(self, layers=(0, 15, 30)):
        self.layers = frozenset(layers)
        if not self.layers:
            raise ValueError("at least one indexer layer is required")
        self.active_layer = None
        self._banks = {}
        self._current_score = {}

    @staticmethod
    def _geometry(source):
        return (tuple(source.shape), source.dtype, source.device)

    def _copy(self, bank, name, source):
        import torch

        target = bank.get(name)
        if target is None:
            target = bank[name] = torch.empty(source.shape, dtype=source.dtype, device=source.device)
        if self._geometry(target) != self._geometry(source):
            raise ValueError(f"indexer snapshot {name}: existing {self._geometry(target)}, new {self._geometry(source)}")
        target.copy_(source)

    def capture_score(self, layer, query, score, lengths, cache, block_table, *, init_blocks, local_blocks):
        import torch

        batch = query.shape[0]
        copies = dict(query=query, score=score, lengths=lengths, block_table=block_table)
        mode = "cpu"
        if query.is_cuda:
            mode = "graph_capture" if torch.cuda.is_current_stream_capturing() else "eager"
        geometry = (mode, tuple((name, self._geometry(source), tuple(source.stride()))
                                for name, source in copies.items()))
        banks = self._banks.setdefault((layer, batch), {})
        bank = banks.setdefault(geometry, {})
        self._current_score[layer, batch] = bank
        for name, source in copies.items():
            self._copy(bank, name, source)
        bank["geometry"] = (init_blocks, local_blocks)
        bank["mode"] = mode
        # Keep the actual operand views. Reading data_ptr() while tracing can
        # force a Dynamo graph break, so resolve pointer metadata after replay.
        bank["operands"] = dict(query=query, score=score, cache=cache,
                                block_table=block_table, lengths=lengths)

    def capture_selection(self, layer, selected):
        bank = self._current_score[layer, selected.shape[1]]
        selections = bank.setdefault("selections", {})
        self._copy(selections, self._geometry(selected), selected)

    def read(self, *, ordinal, rank, captured_batch, actual_batch, private_npz=None,
             expected_lengths=None, expected_selected=None, preferred_mode=None):
        import torch

        if ordinal < 1 or rank < 0:
            raise ValueError("invalid indexer snapshot coordinates")
        banks = {layer: self._banks[layer, captured_batch] for layer in sorted(self.layers)}
        device = next(iter(next(iter(banks.values())).values()))["score"].device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        layers, layouts, raw, snapshot_modes = {}, {}, {}, {}
        for layer, variants in banks.items():
            live = []
            for bank in variants.values():
                if preferred_mode == "eager" and bank["mode"] == "graph_capture":
                    continue
                lengths = bank["lengths"][:actual_batch].cpu().numpy()
                if expected_lengths is not None and not np.array_equal(lengths, expected_lengths):
                    continue
                for view in bank.get("selections", {}).values():
                    selected = view[:, :actual_batch].cpu().numpy()
                    if expected_selected is not None and not np.array_equal(
                            selected.transpose(1, 0, 2).reshape(actual_batch, -1), expected_selected[layer]):
                        continue
                    live.append((bank, lengths, selected))
            preferred = [entry for entry in live if entry[0]["mode"] == preferred_mode]
            if preferred:
                live = preferred
            if len(live) != 1:
                raise ValueError(f"layer {layer} batch {captured_batch}: {len(live)} geometries match live resolver "
                                 f"selection and sequence lengths; candidates={list(variants)}")
            bank, lengths, selected = live[0]
            snapshot_modes[layer] = bank["mode"]
            init, local = bank["geometry"]
            query = bank["query"][:actual_batch].float().cpu().numpy()
            score = bank["score"][:, :actual_batch].cpu().numpy()
            table = bank["block_table"][:actual_batch].cpu().numpy()
            layouts[layer] = {name: _tensor_layout(operand) for name, operand in bank["operands"].items()}
            layers[layer] = summarize(query, score, lengths, selected, actual_batch=actual_batch,
                                      init_blocks=init, local_blocks=local)
            for row, record in enumerate(layers[layer]):
                visible = record["visible_blocks"]
                if visible > table.shape[1]:
                    raise ValueError("indexer visible blocks exceed actual score page table")
                pages = table[row, :visible]
                valid = (pages >= 0) & (pages < layouts[layer]["cache"]["shape"][0])
                record["page_table"] = dict(visible=visible, zeros=int((pages == 0).sum()),
                                            invalid=int((~valid).sum()), distinct=int(np.unique(pages).size),
                                            sha256=sha256(pages.tobytes()).hexdigest())
            if private_npz is not None:
                raw.update({f"layer-{layer}-{key}": value for key, value in (
                    ("query", query), ("score", score), ("seq_lens", lengths),
                    ("block_table", table), ("selected", selected))})
        if private_npz is not None:
            with private_npz.open("xb") as stream:
                np.savez_compressed(stream, **raw)
        cross_layer = aggregate_selections(layers)
        return dict(schema="minimax-indexer-numerics-v2", timing_qualified=False,
                    ordinal=ordinal, rank=rank, cross_layer=cross_layer, layers=layers,
                    captured_batch=captured_batch, actual_batch=actual_batch, score_operand_layouts=layouts,
                    score_snapshot_modes=snapshot_modes)

    def read_dispatch(self, *, ordinal, rank, buckets, actual_batch, private_npz,
                      expected_lengths, expected_selected):
        if len(buckets) > 1:
            raise ValueError("multiple graph replay buckets in one numeric audit dispatch")
        candidates = dict.fromkeys((*buckets, actual_batch))
        errors = []
        for batch in candidates:
            if not all((layer, batch) in self._banks for layer in self.layers):
                continue
            try:
                receipt = self.read(ordinal=ordinal, rank=rank, captured_batch=batch, actual_batch=actual_batch,
                                    private_npz=private_npz, expected_lengths=expected_lengths,
                                    expected_selected=expected_selected,
                                    preferred_mode="graph_capture" if buckets else "eager")
            except ValueError as error:
                errors.append(str(error))
                continue
            return receipt | dict(execution_mode="full_graph_replay" if buckets else "no_full_graph_replay_observed",
                                  graph_bucket=buckets[0] if buckets else None)
        raise ValueError(f"no matching live indexer snapshot for batches {list(candidates)}: {errors}")


def install(*, layers=(0, 15, 30), indexer_module=None, ops_module=None):
    """Patch before capture. Read immediately after the requested replay."""
    if os.environ.get(ENV) != "1":
        return None
    if indexer_module is None:
        from vllm.models.minimax_m3.common import indexer as indexer_module
        from vllm.models.minimax_m3.common.ops import index_topk as ops_module
    cls = indexer_module.MiniMaxM3IndexerTritonImpl
    original_forward = cls.forward
    original_score = ops_module.minimax_m3_index_decode_score
    if getattr(original_forward, "_numeric_audit_installed", False):
        raise RuntimeError("indexer numeric audit is already installed")
    audit = IndexerAudit(layers)

    @wraps(original_forward)
    def forward(self, index_query):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", self.index_cache.prefix)
        if match is None or (layer := int(match[1])) not in audit.layers:
            return original_forward(self, index_query)
        audit.active_layer = layer
        try:
            result = original_forward(self, index_query)
            if result[0] is not None:
                audit.capture_selection(layer, result[0])
            return result
        finally:
            audit.active_layer = None

    @wraps(original_score)
    def score(idx_q, index_kv_cache, block_table, seq_lens, max_seq_len,
              init_blocks, local_blocks, num_kv_heads, decode_query_len,
              max_decode_query_len, score_out=None):
        result = original_score(idx_q, index_kv_cache, block_table, seq_lens, max_seq_len,
                                init_blocks, local_blocks, num_kv_heads, decode_query_len,
                                max_decode_query_len, score_out=score_out)
        if audit.active_layer is not None:
            if decode_query_len != 1 or seq_lens.shape[0] != idx_q.shape[0]:
                raise ValueError("indexer numeric audit requires one query per request")
            audit.capture_score(audit.active_layer, idx_q, result, seq_lens, index_kv_cache, block_table,
                                init_blocks=init_blocks, local_blocks=local_blocks)
        return result

    forward._numeric_audit_installed = True
    cls.forward = forward
    ops_module.minimax_m3_index_decode_score = score
    return audit
