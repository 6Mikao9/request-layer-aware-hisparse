"""Untimed, opt-in pre-decode readback of MiniMax's imported host KV slots."""

from dataclasses import asdict
from hashlib import sha256
import json
import os

import numpy as np


ENV = "VLLM_HMA_POST_ADMISSION_AUDIT"
FAILFAST_ENV = "VLLM_HMA_POST_ADMISSION_FAILFAST"
RECEIPT_GLOB = "post-admission-host-rank-*.json"


def compare_host_layer(source, width, wanted_sha, view, slots, chunk_rows=512):
    """Compare bytes at captured host locations; never read a resident view."""
    if not 1 <= chunk_rows <= 4096 or view.shape[1] != width or view.dtype != np.uint8:
        raise ValueError("host row format differs from sealed payload")
    indices = np.asarray(slots)
    if (indices.ndim != 1 or not indices.size or indices.dtype.kind not in "iu"
            or indices.min() < 0 or indices.max() >= view.shape[0]
            or np.unique(indices).size != indices.size):
        raise ValueError("invalid admitted host locations")
    expected, observed = sha256(), sha256()
    changed_bytes, first_bad = 0, None
    with source.open("rb") as handle:
        for start in range(0, len(indices), chunk_rows):
            locations = indices[start:start+chunk_rows]
            raw = handle.read(len(locations)*width)
            if len(raw) != len(locations)*width:
                raise ValueError("truncated sealed host payload")
            actual = view[locations]
            if actual.shape != (len(locations),width) or actual.dtype != np.uint8:
                raise ValueError("invalid host readback shape or dtype")
            delta = np.frombuffer(raw,dtype=np.uint8).reshape(actual.shape) != actual
            different = np.count_nonzero(delta,axis=1)
            changed_bytes += int(different.sum())
            if first_bad is None and np.any(different):
                first_bad = start + int(np.flatnonzero(different)[0])
            expected.update(raw)
            observed.update(actual.tobytes(order="C"))
        if handle.read(1) or expected.hexdigest() != wanted_sha:
            raise ValueError("sealed host payload checksum differs")
    return dict(rows=len(indices), expected_sha256=wanted_sha,
                observed_sha256=observed.hexdigest(), changed_bytes=changed_bytes,
                first_bad_logical_row=first_bad)


class PostAdmissionHostAudit:
    def __init__(self, wave, directory, *, failfast=False, layers=60):
        self.order = {row["sha"]: index for index,row in enumerate(wave,1)}
        if not self.order or len(self.order) != len(wave):
            raise ValueError("expected a distinct sealed audit cohort")
        self.min_context = min(row["length"] for row in wave)
        self.directory, self.failfast, self.layers = directory, failfast, layers
        self.records = {}
        self.registration_errors = 0
        self.finished = False

    def record_success(self, rid, key, root, identity, hosts, placement, rank):
        # Defer structural failure until the collective audit to preserve
        # the existing import publication and TP vote sequence.
        try:
            if (rid in self.records or key not in self.order or any(key == row[0] for row in self.records.values())
                    or key != identity.input_ids_sha256 or set(hosts) != set(range(self.layers))):
                raise ValueError("invalid successful host audit import")
            self.records[rid] = (
                key, root, identity,
                # Each mapped slot array was created for this import. Keeping
                # the array object avoids duplicating per-layer row metadata.
                {layer:(view,slots) for layer,(view,slots,_) in hosts.items()},
                placement, sha256((root/f"rank-{rank}"/"receipt.json").read_bytes()).hexdigest(),
            )
        except Exception:
            self.registration_errors += 1

    def _read_requests(self, rank):
        for key,root,identity,hosts,placement,receipt_sha in sorted(
            self.records.values(), key=lambda row: self.order[row[0]]
        ):
            if identity.tp != 4:
                raise ValueError("audit requires TP4 source identity")
            directory = root / f"rank-{rank}"
            raw = (directory/"receipt.json").read_bytes()
            if sha256(raw).hexdigest() != receipt_sha:
                raise ValueError("host audit sealed rank receipt changed after import")
            sealed = json.loads(raw)
            if (sealed["rank"] != rank or sealed["identity"] != asdict(identity)
                    or {f"main-{layer}" for layer in hosts} - set(sealed["regions"])):
                raise ValueError("host audit sealed rank identity differs")
            request = dict(cohort_ordinal=self.order[key], initial_placement=placement, layers=[])
            for layer,(view,slots) in sorted(hosts.items()):
                name = f"main-{layer}"
                try:
                    if len(slots) != identity.prompt_tokens:
                        raise ValueError("host audit disagrees with sealed prompt length")
                    width,wanted_sha = sealed["regions"][name]
                    result = compare_host_layer(directory/name,width,wanted_sha,view,slots)
                except Exception as error:
                    result = dict(error_type=type(error).__name__)
                request["layers"].append(dict(layer=layer, **result))
            yield request

    def before_decode(self, progress, counts, verified, *, rank, synchronize, all_ranks_ok):
        # The scheduler progress is common to all ranks, so even a missing
        # local readback snapshot takes the same collective audit path.
        if self.finished or not any(computed >= self.min_context for computed in progress.values()):
            return
        self.finished = True
        receipt = dict(schema="minimax-post-admission-host-audit-v1", rank=rank,
                       timing_qualified=False, scope="captured import host slots before first D",
                       request_count=len(self.order), request_rows=[], error_type=None)
        try:
            synchronize()
            if (self.registration_errors or set(verified) != set(self.records)
                    or {record[0] for record in self.records.values()} != set(self.order)
                    or any(verified[rid] != record[2].prompt_tokens for rid,record in self.records.items())
                    or set(progress) != set(counts) or set(progress)-set(verified)
                    or any(counts[rid] != 1 or progress[rid] != verified[rid] for rid in progress)):
                raise ValueError("invalid post-admission audit boundary")
        except Exception as error:
            receipt["error_type"] = type(error).__name__
        # This vote is also the CPU barrier after local CUDA synchronization.
        ready = all_ranks_ok(receipt["error_type"] is None)
        if ready:
            try:
                for request in self._read_requests(rank):
                    receipt["request_rows"].append(request)
            except Exception as error:
                receipt["error_type"] = type(error).__name__
        elif receipt["error_type"] is None:
            receipt["error_type"] = "PeerBoundaryCheckFailed"
        layers = [layer for request in receipt["request_rows"] for layer in request["layers"]]
        receipt["changed_bytes"] = sum(layer.get("changed_bytes",0) for layer in layers)
        receipt["layer_errors"] = sum("error_type" in layer for layer in layers)
        receipt["local_ok"] = (
            receipt["error_type"] is None and receipt["changed_bytes"] == 0 and receipt["layer_errors"] == 0
        )
        try:
            with (self.directory/f"post-admission-host-rank-{rank}.json").open("x") as output:
                json.dump(receipt,output)
        except OSError:
            receipt["local_ok"] = False
        ok = all_ranks_ok(receipt["local_ok"])
        if self.failfast and not ok:
            raise RuntimeError("post-admission host KV audit failed; inspect diagnostic rank receipts")


def from_environment(mode, wave, directory):
    enabled = os.environ.get(ENV, "0")
    if enabled == "0":
        return None
    failfast = os.environ.get(FAILFAST_ENV, "0")
    if (enabled != "1" or failfast not in ("0","1") or mode != "profiled"
            or not wave or any((row.get("tp"),row.get("import_placement"),row.get("staged_admission"))
                               != (4,"auto",True) for row in wave)):
        raise ValueError("host audit requires a profiled native MiniMax TP4 staged auto wave")
    return PostAdmissionHostAudit(wave,directory,failfast=failfast=="1")
