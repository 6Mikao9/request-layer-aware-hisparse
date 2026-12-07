"""Prepare private, source-disjoint GLM file-PD requests from genuine agent traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(tokenizer, row):
    if ("messages" in row) == ("rendered_prompt" in row):
        raise ValueError("provide exactly one of messages and rendered_prompt")
    if "messages" in row:
        kwargs = dict(tokenize=True, add_generation_prompt=True, return_dict=False)
        if "tools" in row:
            kwargs["tools"] = row["tools"]
        ids = tokenizer.apply_chat_template(row["messages"], **kwargs)
    else:
        ids = tokenizer.encode(row["rendered_prompt"], add_special_tokens=False)
    if not ids or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("tokenizer returned invalid prompt IDs")
    return ids


def prepare(tokenizer, source, out, cuts, per_bucket, seed, revision, max_new_tokens):
    if out.exists() or sorted(set(cuts)) != cuts or min(cuts) < 1 or min(per_bucket, max_new_tokens) < 1:
        raise ValueError("requires a fresh output and positive increasing bucket limits/counts")
    candidates = {}
    source_splits, inputs = {}, {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            group, split = row["source_id"], row["split"]
            if not isinstance(group, str) or not group.strip() or split not in ("train", "holdout"):
                raise ValueError("source_id and explicit train/holdout required")
            if source_splits.setdefault(group, split) != split:
                raise ValueError("source appears in both splits")
            ids = encode(tokenizer, row)
            key = digest(json.dumps(ids, separators=(",", ":")).encode())
            if key in inputs:
                if inputs[key] != split:
                    raise ValueError("token-identical example appears in both splits")
                continue
            inputs[key] = split
            ceiling = next((v for v in cuts if len(ids) <= v), None)
            if ceiling is None:
                continue
            priority = digest(f"{seed}/{key}".encode())
            candidates.setdefault((split, ceiling), []).append((priority, group, key, ids))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp, "pack")
        stage.mkdir(mode=0o700)
        manifest = []
        for split in ("train", "holdout"):
            for ceiling in cuts:
                groups = set()
                for _, group, key, ids in sorted(candidates.get((split, ceiling), [])):
                    if group in groups:
                        continue
                    groups.add(group)
                    rid = "glm-" + digest(f"{revision}/{key}/{max_new_tokens}".encode())[:32]
                    body = dict(rid=rid, input_ids=ids, bootstrap_host="2.2.2.2",
                                bootstrap_room=len(manifest) + 1,
                                sampling_params=dict(temperature=0, max_new_tokens=max_new_tokens))
                    filename = f"{split}/{rid}.json"
                    path = stage / filename
                    path.parent.mkdir(exist_ok=True)
                    data = json.dumps(body, separators=(",", ":")).encode()
                    path.write_bytes(data)
                    manifest.append(dict(split=split, bucket_upper=ceiling, source_id=group,
                                         tokens=len(ids), rid=rid, file=filename, sha256=digest(data)))
                    if len(groups) == per_bucket:
                        break
                if len(groups) < per_bucket:
                    raise ValueError(f"insufficient distinct sources for {split} bucket ending at {ceiling}")
        (stage / "manifest.json").write_text(json.dumps(dict(revision=revision, requests=manifest)), encoding="utf-8")
        os.rename(stage, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "out", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--bucket-ends", type=int, nargs="+", required=True)
    p.add_argument("--per-bucket", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-new-tokens", type=int, default=16)
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if any(path.resolve().is_relative_to(repo) for path in (a.input, a.out)):
        p.error("private traces and generated bundles must reside outside the checkout")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint.resolve(strict=True), local_files_only=True)
    prepare(tokenizer, a.input, a.out, a.bucket_ends, a.per_bucket, a.seed, a.revision, a.max_new_tokens)


if __name__ == "__main__":
    main()
