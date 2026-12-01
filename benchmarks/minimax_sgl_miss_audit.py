"""Diagnostic-only MiniMax SGLang swap reconstruction from pre-swap state."""

from pathlib import Path


def summarize(topk, seq_lens, pre_tokens, *, hot_size, physical_hot_size=None,
              block_size=128, bytes_per_row=512):
    """Count fused token-copy work from batch-ordered input snapshots."""
    if min(hot_size, block_size, bytes_per_row) <= 0:
        raise ValueError("invalid host/hot geometry")
    if physical_hot_size is None:
        physical_hot_size = hot_size
    if physical_hot_size < hot_size:
        raise ValueError("physical hot size cannot be smaller than the LRU scan width")
    if not len(topk) == len(seq_lens) == len(pre_tokens):
        raise ValueError("snapshot batch dimensions differ")
    counts = dict(requests=len(seq_lens), selected_valid_rows=0, duplicate_selected_rows=0,
                  short_path_requests=0, duplicate_hot_rows=0, newest_hits=0,
                  hot_hits=0, token_misses=0)
    for blocks, length, hot in zip(topk, seq_lens, pre_tokens):
        length = int(length)
        if length <= 0 or len(hot) < hot_size:
            raise ValueError("invalid sequence length or truncated hot snapshot")
        selected = [
            token for block in blocks if block >= 0
            for token in range(int(block) * block_size, min((int(block) + 1) * block_size, length))
        ]
        unique = set(selected)
        counts["selected_valid_rows"] += len(selected)
        counts["duplicate_selected_rows"] += len(selected) - len(unique)
        if length <= physical_hot_size:
            counts["short_path_requests"] += 1
            continue
        hot_live = [int(token) for token in hot[:hot_size] if token >= 0]
        resident = set(hot_live)
        counts["duplicate_hot_rows"] += len(hot_live) - len(resident)
        # The newest token bypasses LRU for every occurrence. Hash insertion
        # names only one occurrence of a repeated non-newest token as the hit.
        newest_hits = selected.count(length - 1)
        recent_hits = len((unique - {length - 1}) & resident)
        misses = len(selected) - newest_hits - recent_hits
        if len(hot_live) != len(resident) or misses > hot_size - recent_hits:
            raise ValueError("swap state violates unique hot-token or LRU victim geometry")
        counts["newest_hits"] += newest_hits
        counts["hot_hits"] += recent_hits
        counts["token_misses"] += misses
    counts["nominal_h2d_bytes"] = counts["token_misses"] * bytes_per_row
    return counts


class GraphSnapshot:
    """Dedicated storage reused by replay. Call before the swap on its stream.

    Allocate before capture. Callers provide the full request-slot token table,
    with the LRU rows first, and all captured layers' fixed batch geometry.
    Read immediately after the selected replay, before another replay can write
    the buffers. Diagnostics may synchronize and are excluded from timing.
    """

    def __init__(self, *, layers, batch_size, topk_blocks, hot_size, device,
                 physical_hot_size=None, block_size=128, bytes_per_row=512):
        import torch

        layers = tuple(layers)
        if not layers or len(set(layers)) != len(layers):
            raise ValueError("expected unique snapshot layers")
        if min(batch_size, topk_blocks, hot_size, block_size, bytes_per_row) <= 0:
            raise ValueError("invalid snapshot geometry")
        self.batch_size, self.hot_size = batch_size, hot_size
        self.physical_hot_size = physical_hot_size
        self.block_size, self.bytes_per_row = block_size, bytes_per_row
        self.device = torch.device(device)
        self._captured = set()
        self._slots = {
            layer: (
                torch.empty((batch_size, topk_blocks), dtype=torch.int32, device=device),
                torch.empty(batch_size, dtype=torch.int64, device=device),
                torch.empty(batch_size, dtype=torch.int64, device=device),
                torch.empty((batch_size, hot_size), dtype=torch.int32, device=device),
            ) for layer in layers
        }

    def capture(self, layer_id, topk, seq_lens, req_pool_indices, pre_tokens):
        import torch

        dst_topk, dst_lens, rows, dst_hot = self._slots[layer_id]
        if topk.shape != dst_topk.shape or seq_lens.shape != dst_lens.shape:
            raise ValueError("snapshot inputs do not match captured batch shape")
        if req_pool_indices.shape != rows.shape or pre_tokens.ndim != 2:
            raise ValueError("invalid request-index or hot-table shape")
        if pre_tokens.shape[1] < self.hot_size or pre_tokens.dtype != dst_hot.dtype:
            raise ValueError("invalid hot-table width or dtype")
        dst_topk.copy_(topk)
        dst_lens.copy_(seq_lens)
        rows.copy_(req_pool_indices)
        # Padded rows can use -1; read() excludes them with num_real_reqs.
        rows.clamp_min_(0)
        torch.index_select(pre_tokens[:, :self.hot_size], 0, rows, out=dst_hot)
        self._captured.add(layer_id)

    def read(self, *, ordinal, rank, num_real_reqs, offloaded_layers, private_npz=None):
        import torch

        offloaded = set(offloaded_layers)
        if not 0 < num_real_reqs <= self.batch_size or ordinal < 1 or rank < 0:
            raise ValueError("invalid dispatch coordinates")
        if offloaded - self._captured:
            raise ValueError("offloaded layer has no captured snapshot")
        if offloaded and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        layers, raw = [], {}
        for layer_id, (topk, seq_lens, _, hot) in self._slots.items():
            if layer_id in offloaded:
                arrays = [tensor[:num_real_reqs].cpu().numpy() for tensor in (topk, seq_lens, hot)]
                stats = summarize(*arrays, hot_size=self.hot_size, block_size=self.block_size,
                                  physical_hot_size=self.physical_hot_size,
                                  bytes_per_row=self.bytes_per_row)
                if private_npz is not None:
                    raw.update({f"layer_{layer_id}_{name}": array for name, array
                                in zip(("topk", "seq_lens", "pre_tokens"), arrays)})
            else:
                stats = dict(requests=num_real_reqs, token_misses=0, nominal_h2d_bytes=0)
            layers.append(dict(layer_id=layer_id, offloaded=layer_id in offloaded, **stats))
        if private_npz is not None:
            import numpy as np

            with Path(private_npz).open("xb") as stream:
                np.savez_compressed(stream, **raw)
        return dict(schema="minimax-sgl-preswap-misses-v1", timing_qualified=False,
                    ordinal=ordinal, rank=rank, layers=layers,
                    token_misses=sum(layer["token_misses"] for layer in layers),
                    nominal_h2d_bytes=sum(layer["nominal_h2d_bytes"] for layer in layers))
