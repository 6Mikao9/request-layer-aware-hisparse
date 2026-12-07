"""Bind independent P/D engines to the exact bytes of an indexed safetensors checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def make_manifest(model, mib_per_second=0):
    root = model.resolve(strict=True)
    index_path = root / "model.safetensors.index.json"
    index = index_path.read_bytes()
    shards = sorted(set(json.loads(index)["weight_map"].values()))
    if not shards:
        raise ValueError("empty checkpoint weight map")
    hashes = []
    for name in shards:
        path = root / name
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("unexpected weight shard path in index")
        with path.open("rb") as f:
            before = os.fstat(f.fileno())
            h = hashlib.sha256()
            read = 0
            start = time.monotonic()
            while chunk := f.read(8 * 1024**2):
                h.update(chunk)
                read += len(chunk)
                if mib_per_second > 0:
                    delay = read / (mib_per_second * 1024**2) - (time.monotonic() - start)
                    if delay > 0:
                        time.sleep(delay)
            after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, read, after.st_mtime_ns) or read != after.st_size:
            raise ValueError(f"shard changed while hashing: {name}")
        hashes.append({"filename": name, "bytes": read, "sha256": h.hexdigest()})
    if index_path.read_bytes() != index:
        raise ValueError("weight index changed while hashing")
    return {"version": 1, "index_sha256": hashlib.sha256(index).hexdigest(), "shards": hashes,
            "total_bytes": sum(x["bytes"] for x in hashes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mib-per-second", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists() or args.mib_per_second < 0:
        parser.error("select a new output path and a nonnegative read-rate limit")
    manifest = make_manifest(args.model, args.mib_per_second)
    data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    temp = args.out.with_name(args.out.name + f".{os.getpid()}.tmp")
    try:
        with temp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp, args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps({"shards": len(manifest["shards"]), "bytes": manifest["total_bytes"],
                      "manifest_sha256": hashlib.sha256(data).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
