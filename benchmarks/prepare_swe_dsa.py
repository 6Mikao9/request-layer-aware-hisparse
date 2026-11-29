"""Build private SWE-agent GLM traces. Run as python -m benchmarks.prepare_swe_dsa --help."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .prepare_dsa_requests import encode

REVISION = "68195a1450865274106246d0d0296a1d6807b88e"
BUCKETS = (8192, 12288, 16384, 32768, 65536)


def prefixes(turns, limit, max_chars=None):
    messages, boundaries = [], []
    chars = 0
    for turn in turns:
        role = {"ai": "assistant", "user": "user", "system": "system"}.get(turn["role"])
        if role is None:
            break
        content = turn["text"]
        if role == "system" and not content:
            content = turn.get("system_prompt")
        if not isinstance(content, str) or not content:
            break
        if role == "assistant" and messages and messages[-1]["role"] == "user":
            boundaries.append(len(messages))
        chars += len(content)
        if max_chars is not None and chars > max_chars:
            break
        messages.append(dict(role=role, content=content))
    # Spread probes over real assistant boundaries; never split a turn.
    count = min(limit, len(boundaries))
    for i in range(count):
        end = boundaries[(len(boundaries)-1) * i // (count-1)] if count > 1 else boundaries[-1]
        yield end, messages[:end]


def build(a, tokenizer, parquet):
    ids = parquet.read(columns=["instance_id"]).column(0).to_pylist()
    excluded = set()
    if a.history:
        for line in a.history.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "instance_id" in row:
                excluded.add(row["instance_id"])
            if a.history_row_key in row:
                index = int(row[a.history_row_key])
                if not 0 <= index < len(ids):
                    raise ValueError("historical shard row index out of bounds")
                excluded.add(ids[index])
            elif "instance_id" not in row:
                raise ValueError("missing historical row key; set --history-row-key")
    # Scan only real generation boundaries, retaining one row number per issue.
    # A second bounded Parquet pass reads the winners without retaining full traces.
    representatives = {}
    index = -1
    for batch in parquet.iter_batches(batch_size=a.batch_size, columns=["instance_id", "trajectory"]):
        for row in batch.to_pylist():
            index += 1
            source = row["instance_id"]
            if not source or source in excluded:
                continue
            for end, messages in prefixes(row["trajectory"], 1, a.max_chars):
                score = (sum(len(m["content"]) for m in messages), end, -index)
                if source not in representatives or score > representatives[source]:
                    representatives[source] = score
    selected_rows = {-score[2] for score in representatives.values()}
    fingerprints, counts = set(), Counter()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    stages = {"train": (a.per_bucket+1)//2, "holdout": a.per_bucket//2}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage = Path(tmp, "pack")
        stage.mkdir(mode=0o700)
        manifest, index, probes = [], -1, 0
        with (stage/"workloads.jsonl").open("w", encoding="utf-8") as load:
            for batch in parquet.iter_batches(batch_size=a.batch_size, columns=["instance_id","trajectory"]):
                for row in batch.to_pylist():
                    index += 1
                    source = row["instance_id"]
                    if index not in selected_rows:
                        continue
                    split = "holdout" if int(digest(source.encode())[:8],16)%2 else "train"
                    if all(counts[split,b] >= stages[split] for b in BUCKETS):
                        continue
                    best = None
                    for end, messages in prefixes(row["trajectory"], a.max_prefixes, a.max_chars):
                        # Bound tokenizer work for unusually large single traces without changing prompts.
                        if sum(len(m["content"]) for m in messages) > a.max_chars:
                            continue
                        tokens = encode(tokenizer, dict(messages=messages))
                        probes += 1
                        b = next((b for b in BUCKETS if len(tokens) <= b), None)
                        if b is None or counts[split,b] >= stages[split]:
                            continue
                        token_hash = digest(json.dumps(tokens,separators=(",",":")).encode())
                        if token_hash in fingerprints:
                            continue
                        score = (-b, -len(tokens))
                        if best is None or score < best[0]:
                            best = score, b, tokens, end, token_hash
                    if best is None:
                        continue
                    _, b, tokens, end, token_hash = best
                    fingerprints.add(token_hash)
                    counts[split,b] += 1
                    rid = "glm-" + digest(f"{a.model_revision}/{source}/{end}/{token_hash}/{a.max_new_tokens}".encode())[:32]
                    body = dict(rid=rid, input_ids=tokens, bootstrap_host="2.2.2.2", bootstrap_room=len(manifest)+1,
                                sampling_params=dict(temperature=0,max_new_tokens=a.max_new_tokens))
                    blob = json.dumps(body,separators=(",",":")).encode()
                    file = f"{split}/{rid}.json"
                    (stage/split).mkdir(exist_ok=True)
                    (stage/file).write_bytes(blob)
                    manifest.append(dict(file=file, sha256=digest(blob), rid=rid, split=split, source_id=source,
                                         origin_row=index, before_ai_turn=end, tokens=len(tokens), bucket_upper=b))
                    load.write(json.dumps(dict(request_alias=rid,workload=f"swe-{split}-{b}",input_ids=tokens,
                                               max_new_tokens=a.max_new_tokens))+"\n")
                if all(counts[s,b] >= q for s,q in stages.items() for b in BUCKETS):
                    break
        summary = {s:{str(b):counts[s,b] for b in BUCKETS} for s in stages}
        (stage/"manifest.json").write_text(json.dumps(dict(dataset="nebius/SWE-agent-trajectories",
            revision=REVISION, shard=a.parquet.name, checkpoint=str(a.checkpoint.resolve()),
            model_revision=a.model_revision, per_split_target=stages, counts=summary, tokenizations=probes,
            excluded_instances=len(excluded), requests=manifest)),encoding="utf-8")
        if a.out.exists():
            raise FileExistsError(a.out)
        os.rename(stage,a.out)
        print(json.dumps(summary))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("parquet","checkpoint","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--model-revision",required=True)
    p.add_argument("--history",type=Path)
    p.add_argument("--history-row-key",default="origin_row")
    p.add_argument("--per-bucket",type=int,default=48)
    p.add_argument("--max-prefixes",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-chars",type=int,default=400000)
    p.add_argument("--max-new-tokens",type=int,default=16)
    a=p.parse_args()
    if a.parquet.name != "train-00000-of-00012.parquet":
        p.error("expects shard 00000 from the pinned revision")
    if min(a.per_bucket,a.max_prefixes,a.batch_size,a.max_chars,a.max_new_tokens)<1 or a.out.exists():
        p.error("use positive limits and a fresh output")
    if any(path.resolve().is_relative_to(Path(__file__).resolve().parents[1]) for path in (a.parquet,a.out)):
        p.error("use private paths outside the checkout")
    from pyarrow.parquet import ParquetFile
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.checkpoint.resolve(strict=True),local_files_only=True)
    build(a,tokenizer,ParquetFile(a.parquet))


if __name__=="__main__":
    main()
