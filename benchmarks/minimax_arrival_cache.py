"""Preload and validate the per-rank CPU source bank for virtual PD arrivals."""

import json
import math
from pathlib import Path
import re

import torch

from benchmarks.minimax_arrival_cpu_runs import plan_cpu_main_copy, try_copy_cpu_main
from benchmarks.minimax_arrival_manifest import SCHEMA as PLAN_SCHEMA
from benchmarks.minimax_native_tp8_capsule import checked, compact, digest


TP = 8
LAYERS = 60
HEAD_DIM = 128
BANK_SIZE = 16
SHA = re.compile(r"[a-f0-9]{64}")


def _input_digest(ids):
    return digest(compact(list(ids)))


def _sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _read_payload(path, size, checksum):
    raw = bytearray(size)
    with path.open("rb", buffering=0) as stream:
        if path.stat().st_size != size or stream.readinto(raw) != size or stream.read(1):
            raise ValueError("wrong capsule layer byte size")
    if digest(raw) != checksum:
        raise ValueError("changed capsule layer bytes")
    return raw


class ArrivalCache:
    """One rank's borrowed read-only CPU tensor views and validated restores.

    Callers must not mutate results of get(). The source bank persists for the
    entire worker lifetime, including any asynchronous copies from pinned memory.
    """

    @classmethod
    def load(cls, root, plan, rank, source_ids, *, max_bytes, pin_memory=False,
             cpu_contiguous_copy=False, cpu_main_copy_max_runs=0):
        return cls._load(root, plan, rank, source_ids, max_bytes=max_bytes, pin_memory=pin_memory,
                         layers=LAYERS, head_dim=HEAD_DIM, bank_size=BANK_SIZE,
                         cpu_contiguous_copy=cpu_contiguous_copy,
                         cpu_main_copy_max_runs=cpu_main_copy_max_runs)

    @classmethod
    def _load(cls, root, plan, rank, source_ids, *, max_bytes, pin_memory, layers, head_dim, bank_size,
              cpu_contiguous_copy=False, cpu_main_copy_max_runs=0):
        root = Path(root)
        if (type(rank) is not int or not 0 <= rank < TP or type(max_bytes) is not int or max_bytes <= 0
                or type(pin_memory) is not bool or type(cpu_contiguous_copy) is not bool
                or type(cpu_main_copy_max_runs) is not int or cpu_main_copy_max_runs < 0
                or plan["schema"] != PLAN_SCHEMA
                or plan["tp_size"] != TP or not _sha(plan["capsule_sha256"])):
            raise ValueError("invalid cache rank, budget, or arrival plan")
        manifest = json.loads(checked(root / "manifest.json", plan["capsule_sha256"]))
        if (manifest["schema"] != "minimax-native-tp8-v1"
                or manifest["identity"] != plan["wave_identity"]):
            raise ValueError("different capsule schema or sealed wave identity")
        sources = plan["sources"]
        if len(sources) != bank_size or digest(compact(sources)) != plan["source_bank_sha256"]:
            raise ValueError("different plan source bank")
        cache = cls()
        cache.rank, cache.layers, cache.head_dim = rank, layers, head_dim
        cache.cpu_contiguous_copy = cpu_contiguous_copy
        cache.cpu_main_copy_max_runs = cpu_main_copy_max_runs
        cache.cpu_main_copy_stats = dict(requests=0, fast_tensor_copies=0,
                                         run_tensor_copies=0, scatter_tensor_copies=0)
        cache._metadata, cache._data, cache._transport = {}, {}, {}
        cache._qualified, cache._allowed = {}, set()
        source_chunks = {}
        for source in sources:
            rid, input_sha, selector, rows = (source[name] for name in (
                "source_rid", "input_sha", "selector_manifest_sha256", "prompt_tokens"))
            if (type(rid) is not str or not rid or rid in cache._metadata
                    or not _sha(input_sha) or not _sha(selector)
                    or type(rows) is not int or rows <= 0 or rid not in source_ids
                    or rid not in manifest["requests"]):
                raise ValueError("invalid or foreign source identity")
            ids = list(source_ids[rid])
            item = manifest["requests"][rid]
            if (len(ids) != rows or _input_digest(ids) != input_sha or item["input_sha"] != input_sha
                    or item["selector_manifest"] != selector or len(item["ranks"]) != TP
                    or type(item["first"]) is not int or item["first"] < 0
                    or not math.isfinite(item["boundary_logprob"])):
                raise ValueError("source input, selector, or capsule geometry differs")
            for chunks in item["ranks"]:
                cursor = 0
                for start, count, checksum in chunks:
                    if (type(start) is not int or start != cursor or type(count) is not int
                            or count <= 0 or not _sha(checksum)):
                        raise ValueError("invalid continuous source chunk coverage")
                    cursor += count
                if cursor != rows:
                    raise ValueError("incomplete source chunk coverage")
            cache._metadata[rid] = (input_sha, selector, rows, item["first"], item["boundary_logprob"])
            source_chunks[rid] = (ids, item["ranks"][rank])
        if len({item[0] for item in cache._metadata.values()}) != bank_size:
            raise ValueError("source bank inputs must be distinct")
        for arrival in plan["arrivals"]:
            live, source = arrival["transport_rid"], arrival["source_rid"]
            if (type(live) is not str or not live or live in cache._transport
                    or live in manifest["requests"] or source not in cache._metadata):
                raise ValueError("invalid transport-to-source binding")
            cache._transport[live] = source

        row_bytes = 3 * head_dim * 2
        cache.payload_bytes = layers * row_bytes * sum(item[2] for item in cache._metadata.values())
        largest_chunk = max(count for _, chunks in source_chunks.values() for _, count, _ in chunks)
        cache.peak_payload_bytes = cache.payload_bytes + row_bytes * largest_chunk
        if cache.payload_bytes != plan["resources"]["source_bank_bytes_per_rank"]:
            raise ValueError("different plan source bank size")
        if cache.peak_payload_bytes > max_bytes:
            raise ValueError(f"source bank and layer staging need {cache.peak_payload_bytes} bytes")

        for rid, (ids, chunks) in source_chunks.items():
            rank_root = root / digest(rid.encode()) / str(rank)
            data = torch.empty((layers, 3, len(ids), 1, head_dim), dtype=torch.bfloat16,
                               device="cpu", pin_memory=pin_memory)
            for start, count, checksum in chunks:
                path = rank_root / str(start)
                receipt = json.loads(checked(path / "receipt", checksum))
                if (receipt["rank"] != rank or receipt["rid"] != rid or receipt["prefix"] != start
                        or receipt["count"] != count or receipt["dtype"] != "torch.bfloat16"
                        or receipt["input_sha"] != _input_digest(ids[start:start + count])
                        or len(receipt["files"]) != layers or any(not _sha(sha) for sha in receipt["files"])):
                    raise ValueError("different capsule chunk rank, input, or layer coverage")
                for layer, sha in enumerate(receipt["files"]):
                    raw = _read_payload(path / str(layer), count * row_bytes, sha)
                    source = torch.frombuffer(raw, dtype=torch.bfloat16).view(3, count, 1, head_dim)
                    data[layer, :, start:start + count].copy_(source)
                    del source, raw
            cache._data[rid] = data
        return cache

    def get(self, source_rid, layer):
        """Borrow three CPU views in native K, V, index K order."""
        if type(layer) is not int or not 0 <= layer < self.layers:
            raise ValueError("invalid source layer")
        return tuple(self._data[source_rid][layer].unbind(0))

    def allow_nonreadback(self):
        """Enable only destination device pairs qualified for every source."""
        allowed = {pair for pair, sources in self._qualified.items()
                   if sources == self._metadata.keys()}
        if not allowed:
            raise ValueError("all sources require successful bytewise qualification")
        self._allowed = allowed

    def bound_source(self, entry, rank, ids, *, readback):
        live = entry["rid"]
        rid = self._transport.get(live)
        if rid is None and readback and live in self._metadata:
            rid = live
        if (rid is None or type(rank) is not int or rank != self.rank
                or type(readback) is not bool or entry.get("source_rid", rid) != rid):
            raise ValueError("restore is not bound to this source and rank")
        input_sha, selector, count, first, logprob = self._metadata[rid]
        if len(ids) != count or _input_digest(ids) != input_sha or entry["sha"] != selector:
            raise ValueError("restore input or selector differs from sealed source")
        return rid, count, first, logprob

    def prepare_cpu_main(self, entry, rank, ids, main, rows, *, readback=True):
        from benchmarks.minimax_arrival_cpu_ticket import CpuMainTicket
        rid, _, _, _ = self.bound_source(entry, rank, ids, readback=readback)
        return CpuMainTicket(self, entry["rid"], rid,
                             [(main.k_buffer[layer], main.v_buffer[layer]) for layer in range(self.layers)], rows)

    def restore(self, entry, rank, ids, main, pool, rows, index_rows, *, readback=True, cpu_ticket=None):
        """Restore a sealed source for qualification or a planned transport RID.

        GPU copies execute on the caller's current stream. The caller owns any
        cross-stream ordering before the restored rows can be consumed or reused.
        """
        live = entry["rid"]
        rid, count, first, logprob = self.bound_source(entry, rank, ids, readback=readback)

        destinations = [
            (main.k_buffer[layer], main.v_buffer[layer], pool.get_index_k_buffer(layer))
            for layer in range(self.layers)
        ]
        devices = tuple(dst.device for dst in destinations[0])
        pair = (devices[0], devices[2])
        if devices[0] != devices[1] or (not readback and pair not in self._allowed):
            raise ValueError("restore destination pair has no all-source qualification")
        for layer in destinations:
            for dst, device in zip(layer, devices, strict=True):
                if dst.device != device or dst.dtype != torch.bfloat16 or dst.shape[1:] != (1, self.head_dim):
                    raise ValueError("different cache destination dtype, device, or geometry")
        locations = []
        main_limit = None
        for fields, indices, minimum in (((0, 1), rows, 0), ((2,), index_rows, 1)):
            if (indices.ndim != 1 or indices.numel() != count
                    or indices.dtype not in (torch.int32, torch.int64)):
                raise ValueError("invalid restore row indices")
            lo, hi = torch.aminmax(indices)
            limit = min(layer[i].shape[0] for layer in destinations for i in fields)
            if fields[0] == 0:
                main_limit = limit
            if int(lo) < minimum or int(hi) >= limit or indices.unique().numel() != count:
                raise ValueError("out-of-range or duplicate restore row")
            location = indices.to(device=devices[fields[0]], dtype=torch.long)
            locations.extend([location] * len(fields))
        start = None
        run_plan = None
        if cpu_ticket is not None:
            stats = cpu_ticket.consume(self, live, rid, destinations, locations[0])
            for key, value in stats.items():
                self.cpu_main_copy_stats[key] += value
        elif devices[0].type == "cpu":
            if self.cpu_main_copy_max_runs and self.head_dim == 128:
                run_plan = plan_cpu_main_copy(locations[0], target_rows=main_limit,
                                              max_runs=self.cpu_main_copy_max_runs)
            elif self.cpu_contiguous_copy:
                main_rows = locations[0]
                if count == 1 or bool((main_rows[1:] - main_rows[:-1] == 1).all()):
                    start = int(main_rows[0])
        for layer_id, layer in enumerate(destinations):
            for part, (src, dst, indices) in enumerate(zip(self.get(rid, layer_id), layer, locations, strict=True)):
                if cpu_ticket is not None and part < 2:
                    pass
                elif run_plan is not None and part < 2 and try_copy_cpu_main(run_plan, dst, src):
                    self.cpu_main_copy_stats["run_tensor_copies"] += 1
                elif (start is not None and part < 2 and dst.is_contiguous()
                        and src.device.type == "cpu" and src.dtype == torch.bfloat16 and src.is_contiguous()):
                    dst.narrow(0, start, count).copy_(src)
                    self.cpu_main_copy_stats["fast_tensor_copies"] += 1
                else:
                    dst.index_copy_(0, indices, src.to(dst.device, non_blocking=src.is_pinned()))
                    if part < 2 and dst.device.type == "cpu":
                        self.cpu_main_copy_stats["scatter_tensor_copies"] += 1
                if readback:
                    actual = dst.index_select(0, indices).cpu().contiguous()
                    if not torch.equal(actual.view(torch.uint8), src.view(torch.uint8)):
                        raise ValueError("native restore failed bytewise readback")
        if readback:
            self._qualified.setdefault(pair, set()).add(rid)
        self.cpu_main_copy_stats["requests"] += 1
        return first, logprob
