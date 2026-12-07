"""Rank-local SSD transport for canonical MiniMax HMA rows; caller owns scheduler admission."""
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from benchmarks.vllm_hma_geometry import MINIMAX


def digest(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Identity:
    checkpoint_sha256: str
    tokenizer_sha256: str
    runtime_layout_sha256: str
    input_ids_sha256: str
    prompt_tokens: int
    first_token: int
    tp: int = 8

    def validate(self):
        import re
        for name, value in asdict(self).items():
            if name.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("invalid snapshot identity")
        if self.tp not in (4, 8) or self.prompt_tokens < 1 or self.first_token < 0:
            raise ValueError("wrong TP or request boundary")


class NativeRows:
    """Torch CPU/CUDA block view with r29 stride(0), including padded/shared host blocks."""

    def __init__(self, blocks, row_bytes):
        import torch
        if blocks.ndim < 2 or row_bytes < 1 or blocks.stride(-1) != 1:
            raise ValueError("unsupported native block geometry")
        # view, never reshape: a detached contiguous copy would drop destination writes.
        self.pages = blocks.view(torch.uint8).view(blocks.shape[0], -1)
        if self.pages.shape[1] % row_bytes or self.pages.stride(1) != 1:
            raise ValueError("partial or strided row")
        if self.pages.stride(0) < self.pages.shape[1]:
            raise ValueError("overlapping native cache pages")
        self.per_page = self.pages.shape[1] // row_bytes
        self.shape = (self.pages.shape[0] * self.per_page, row_bytes)
        self.ndim, self.dtype = 2, np.uint8
        self.offset = torch.arange(row_bytes, device=blocks.device)

    def _indices(self, rows):
        import torch
        slots = torch.as_tensor(rows, dtype=torch.int64, device=self.pages.device)
        return (slots // self.per_page)[:, None], (slots % self.per_page)[:, None] * self.shape[1] + self.offset

    def __getitem__(self, rows):
        return self.pages[self._indices(rows)].cpu().numpy()

    def __setitem__(self, rows, values):
        import torch
        self.pages[self._indices(rows)] = torch.from_numpy(values.copy()).to(self.pages.device)

class GLMIndexRows(NativeRows):
    """Read/write the native CUDA writer's K and scale planes as one SSD record."""

    def _indices(self, rows):
        import torch
        if self.shape[1] != 132:
            raise ValueError("unknown GLM index width")
        slots = torch.as_tensor(rows, dtype=torch.int64, device=self.pages.device)
        token = (slots % self.per_page)[:, None]
        col = torch.where(self.offset < 128, token * 128 + self.offset,
                          self.per_page * 128 + token * 4 + self.offset - 128)
        return (slots // self.per_page)[:, None], col


def registered_view(tensor, width, field, geom):
    cls = GLMIndexRows if (geom.family, field) == ("glm51", "index") else NativeRows
    return cls(tensor, width)


def region_keys():
    return [(role, layer) for layer in range(60) for role in ("main", "index")]


def check(rows, identity, rank, geometry=MINIMAX):
    identity.validate()
    if rank not in range(identity.tp) or set(rows) != set(geometry.keys()):
        raise ValueError("expected all configured main and index regions for this TP rank")
    for tensor, locations in rows.values():
        if tensor.ndim != 2 or tensor.shape[1] < 1 or tensor.dtype != np.uint8:
            raise ValueError("provide canonical two-dimensional byte rows")
        if (len(locations) != identity.prompt_tokens or len(set(locations)) != len(locations)
                or min(locations) < 0 or max(locations) >= tensor.shape[0]):
            raise ValueError("incomplete or aliased logical-to-physical row mapping")


def capture(root, identity, rank, rows, geometry=MINIMAX):
    """Inputs are native backing byte views indexed by request-specific physical rows."""
    check(rows, identity, rank, geometry)
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)/"rank"
        staging.mkdir(mode=0o700)
        metadata = {}
        for role, layer in geometry.keys():
            view, slots = rows[role, layer]
            key = f"{role}-{layer}"
            h = hashlib.sha256()
            with (staging/key).open("xb") as out:
                for pos in range(0, len(slots), 512):
                    payload = view[slots[pos:pos+512]].tobytes(order="C")
                    out.write(payload)
                    h.update(payload)
                out.flush()
                os.fsync(out.fileno())
            metadata[key] = [view.shape[1],h.hexdigest()]
        (staging/"receipt.json").write_text(json.dumps(dict(schema=geometry.schema,
                 identity=asdict(identity),rank=rank,regions=metadata),sort_keys=True))
        staging.rename(root/f"rank-{rank}")


def restore(root, identity, rank, rows):
    """All ranks must vote success before the scheduler publishes these fresh, isolated slots."""
    if identity.tp != 8:
        raise ValueError("decoder requires a TP8 snapshot")
    check(rows, identity, rank)
    root = Path(root)
    receipts = [json.loads((root/f"rank-{i}/receipt.json").read_bytes()) for i in range(8)]
    keys = {f"{role}-{layer}" for role, layer in region_keys()}
    for i, r in enumerate(receipts):
        if (r["schema"] != "vllm-minimax-hma-rows-v1" or r["rank"] != i or r["identity"] != asdict(identity)
                or set(r["regions"]) != keys):
            raise ValueError("incomplete snapshot or boundary mismatch across ranks")
    directory = root/f"rank-{rank}"
    for role, layer in region_keys():
        key = f"{role}-{layer}"
        view, slots = rows[role, layer]
        width, expected = receipts[rank]["regions"][key]
        if width != view.shape[1]:
            raise ValueError("destination layout differs")
        h = hashlib.sha256()
        with (directory/key).open("rb") as src:
            for pos in range(0,len(slots),512):
                dst = slots[pos:pos+512]
                raw = src.read(len(dst)*width)
                if len(raw) != len(dst)*width:
                    raise ValueError("short region")
                view[dst] = np.frombuffer(raw,np.uint8).reshape(len(dst),width)
                h.update(view[dst].tobytes(order="C"))
            if src.read(1) or h.hexdigest() != expected:
                raise ValueError("destination readback mismatch")
    return identity.first_token



def source_pages(coordinator, request_id, prompt_tokens):
    """Freeze P's r29 main-page map while its scheduler holds the request allocation."""
    managers = coordinator.resident_managers
    if not managers or coordinator.host_manager is None or prompt_tokens < 1:
        raise ValueError("not an allocated HMA request")
    width = managers[0].block_size
    if any(m.block_size != width for m in managers):
        raise ValueError("mixed resident page sizes")
    state = coordinator._get_request_state(request_id)
    if state.pending_pages:
        raise ValueError("spill DMA has not completed")
    host = coordinator.host_manager.req_to_blocks[request_id]
    result = []
    for page in range((prompt_tokens + width - 1) // width):
        count = min(width,prompt_tokens-page*width)
        blocks = [m.get_resident_page(request_id,page) for m in managers]
        if all(block is not None and not block.is_null for block in blocks):
            result.append(dict(source="resident", blocks=[block.block_id for block in blocks], length=count))
            continue
        index, offset = divmod(page,coordinator.pages_per_host_block)
        if count != width or page not in state.valid_pages or index >= len(host) or host[index].is_null:
            raise ValueError("missing valid history or resident partial tail")
        result.append(dict(source="host",block=host[index].block_id,offset=offset,length=count))
    return result
