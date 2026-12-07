"""Repack sealed r29 MiniMax TP4 rows into a TP8 wave candidate."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import tempfile

from benchmarks.vllm_hma_geometry import MINIMAX, from_model
from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_hma_ssd import Identity

PINS = {
    "models/minimax_m3/common/indexer.py": "bf9315fa2fb655bebc2ce162f35f83f62d3bf1e5b32dd811369f795069b9588b",
    "models/minimax_m3/nvidia/sparse_attention_msa.py": "c483658d8a63b66a6ce2b758e6e07010af24d1ba9c183636cf812d80a9ddfae3",
    "model_executor/layers/linear.py": "cf3850c155de429a2eb3eb007966c5e4a6761e67d305abda1f63cc5479ef64b1",
    "models/minimax_m3/nvidia/model.py": "f8a3cdf42cad1db86030b5b2fa9478d412e11fe15e75f1800fa1d1ad57c69976",
    "models/minimax_m3/nvidia/indexer_msa.py": "9f23ec9daccd28201fe3e467b475a3637531d91154b97d98f94f2dadf4117b08",
}


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)


def pin_source(root):
    for name, sha in PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
            raise ValueError("unexpected r29 source: " + name)


def check_model(model):
    if from_model(model)!=MINIMAX:
        raise ValueError("TP4 repack requires the MiniMax M3 checkpoint")
    index = model / "model.safetensors.index.json"
    if index.exists():
        weights = read(index)
        files = set(weights["weight_map"].values())
        total = sum((model / name).stat().st_size for name in files)
        return dict(
            storage_bytes=total, mean_storage_per_tp4_rank_bytes=(total + 3) // 4
        )
    return dict(storage_bytes=None)


def repack_request(entry, dest, *, link_sealed=False):
    src = Path(entry["capture"])
    ids = read(Path(entry["input_ids"]))
    ref = read(Path(entry["reference"]))
    job = read(src / "job.json")
    key = ids_hash(ids)
    if (
        not ids
        or job.get("tp") != 4
        or ref["input_ids_sha256"] != key
        or job["input_ids_sha256"] != key
        or job["prompt_tokens"] != len(ids)
    ):
        raise ValueError("TP4 input identity mismatch")
    check_model(Path(job["model"]))
    out = dest / key
    out.mkdir(mode=0o700)
    write(out / "input-ids.json", ids)
    write(out / "reference.json", ref)
    write(out / "job.json", dict(job, tp=8, repacked_from_tp=4))
    if ref.get("terminal_at_boundary"):
        if (
            ref.get("finish_reason") != "stop"
            or ref.get("output_policy") != "natural"
            or len(ref["tokens"]) > 1
        ):
            raise ValueError("invalid terminal boundary")
        return key
    proof = read(src / "complete.json")
    token = proof["first_token"]
    suffix = ref["decode_tokens"]
    native = ref["producer_tokens"]
    if (
        proof["tp"] != 4
        or proof["input_sha256"] != key
        or proof["rank_regions"] != 120
        or ref["boundary_token"] != token
        or ref["tokens"] != [token, *suffix]
        or not native
        or native[0] != token
        or native[1:] != suffix[: len(native) - 1]
        or not suffix
    ):
        raise ValueError(
            "missing independent native continuation or inconsistent boundary"
        )
    expected = {
        f"{role}-{layer}": MINIMAX.main_width if role == "main" else MINIMAX.index_width
        for role, layer in MINIMAX.keys()
    }
    ref_identity = None
    indices = {}
    for r in range(4):
        directory = src / f"rank-{r}"
        receipt_bytes = (directory / "receipt.json").read_bytes()
        recorded = ref.get("rank_receipt_sha256")
        if recorded is not None and (
            len(recorded) != 4
            or hashlib.sha256(receipt_bytes).hexdigest() != recorded[r]
        ):
            raise ValueError(f"native reference differs from rank {r} receipt")
        meta = json.loads(receipt_bytes)
        ident = Identity(**meta["identity"])
        ident.validate()
        if (
            meta["schema"] != MINIMAX.schema
            or meta["rank"] != r
            or set(meta["regions"]) != set(expected)
            or ident.tp != 4
            or ident.input_ids_sha256 != key
            or ident.prompt_tokens != len(ids)
            or ident.first_token != token
            or ident.checkpoint_sha256 != job["checkpoint_sha256"]
            or ident.tokenizer_sha256 != job["tokenizer_sha256"]
            or ref_identity not in (None, ident)
        ):
            raise ValueError("TP4 rank identity or region set mismatch")
        ref_identity = ident
        first = out / f"rank-{2 * r}"
        second = out / f"rank-{2 * r + 1}"
        first.mkdir()
        second.mkdir()
        for name, width in expected.items():
            w, sha = meta["regions"][name]
            h = hashlib.sha256()
            size = 0
            source_path, target_path = directory / name, first / name
            if link_sealed:
                # Link first, then verify that exact inode, even if a path changes.
                os.link(source_path, target_path)
                with target_path.open("rb") as source:
                    size = os.fstat(source.fileno()).st_size
                    h = hashlib.file_digest(source, "sha256")
            else:
                with source_path.open("rb") as source, target_path.open("xb") as target:
                    while chunk := source.read(2**20):
                        size += len(chunk)
                        target.write(chunk)
                        h.update(chunk)
            if w != width or size != len(ids) * width or h.hexdigest() != sha:
                raise ValueError(f"TP4 rank {r} invalid geometry or bytes for {name}")
            if name.startswith("index-") and indices.setdefault(name, sha) != sha:
                raise ValueError(f"replicated index bytes disagree at {name}")
            os.link(first / name, second / name)
        for rank in (r * 2, r * 2 + 1):
            write(
                out / f"rank-{rank}" / "receipt.json",
                dict(meta, rank=rank, identity=asdict(replace(ident, tp=8))),
            )
    write(
        out / "complete.json",
        dict(
            proof,
            tp=8,
            source_tp=4,
            source_rank_by_target=[0, 0, 1, 1, 2, 2, 3, 3],
            qualification="requires live TP8 layout, rank readback and greedy suffix",
        ),
    )
    return key


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vllm-source", type=Path, required=True)
    p.add_argument(
        "--link-sealed", action="store_true",
        help="share verified region files on one filesystem; mount captures read-only for D",
    )
    a = p.parse_args()
    pin_source(a.vllm_source)
    os.umask(0o077)
    dest = a.out.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "cohort"
        stage.mkdir()
        entries = []
        for e in read(a.cohort):
            key = repack_request(e, stage, link_sealed=a.link_sealed)
            root = dest / key
            entries.append(
                dict(
                    capture=str(root),
                    input_ids=str(root / "input-ids.json"),
                    reference=str(root / "reference.json"),
                )
            )
        if not entries:
            raise ValueError("empty cohort")
        write(stage / "cohort.json", entries)
        stage.rename(dest)


if __name__ == "__main__":
    main()
