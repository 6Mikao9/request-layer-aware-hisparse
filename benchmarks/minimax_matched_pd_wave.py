"""Freeze the same private MiniMax input order for SGLang file restore and vLLM prefill."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def freeze(sealed, capture, out, low, high, batch, split):
    if not 0 < low < high or batch < 1 or out.exists():
        raise ValueError("require a new output path, valid length range and positive batch")
    workload = json.loads((sealed / "manifest.json").read_bytes())["workload_sha256"]
    receipts = {}
    with (capture / "completed.jsonl").open("rb") as ledger:
        for line in ledger:
            if not line.endswith(b"\n"):
                break  # Producer may still be appending the next receipt.
            r = json.loads(line)
            rid = r["rid"]
            if not re.fullmatch(r"tp4-[0-9a-f]{24}", rid) or rid in receipts:
                raise ValueError("unexpected or duplicate producer request ID")
            receipts[rid] = r
    selected = []
    tags = set()
    hasher = hashlib.sha256()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pack = Path(tmp) / "cohort"
        pack.mkdir(mode=0o700)
        with (sealed / "requests.jsonl").open("rb") as src, (pack / "vllm-inputs.jsonl").open("xb") as dst:
            for line in src:
                hasher.update(line)
                if len(selected) == batch:
                    continue
                row = json.loads(line)
                ids = row["input_ids"]
                if row["split"] != split or not low <= len(ids) < high or row["source_tag"] in tags:
                    continue
                token_hash = digest(json.dumps(ids, separators=(",", ":")).encode())
                rid = "tp4-" + token_hash[:24]
                if rid not in receipts:
                    continue
                receipt = receipts[rid]
                data = (capture / "requests" / rid / "manifest.json").read_bytes()
                manifest = json.loads(data)
                if (digest(data) != receipt["manifest_sha256"] or manifest["input_sha256"] != token_hash
                        or manifest["workload_sha256"] != workload or manifest["source_tag"] != row["source_tag"]
                        or manifest["request_alias"] != row["request_alias"] or len(ids) != manifest["prompt_tokens"]
                        or len(ids) != receipt["prompt_tokens"] or manifest["index_replicas_equal"] is not True):
                    raise ValueError("producer receipt differs from sealed input")
                selected.append((rid, len(ids), token_hash))
                tags.add(row["source_tag"])
                dst.write(json.dumps({"input_ids": ids}, separators=(",", ":")).encode() + b"\n")
        if workload != hasher.hexdigest() or len(selected) != batch:
            raise ValueError(f"workload digest mismatch or too few completed sources ({len(selected)}/{batch})")
        wave = {"split": split, "rids": [r[0] for r in selected]}
        (pack / "sglang-wave.json").write_text(json.dumps(wave))
        lengths = [r[1] for r in selected]
        summary = {"requested_batch": batch, "distinct_sources": len(tags), "split": split,
                   "sealed_sha256": workload, "min_input_tokens": min(lengths), "max_input_tokens": max(lengths),
                   "ordered_inputs_sha256": digest(json.dumps([r[2] for r in selected]).encode())}
        (pack / "summary.json").write_text(json.dumps(summary))
        pack.rename(out)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sealed", "capture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("low", "high", "batch"):
        parser.add_argument("--" + name, type=int, required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(freeze(**vars(args))))
