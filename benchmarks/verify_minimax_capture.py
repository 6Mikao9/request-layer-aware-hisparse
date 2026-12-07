"""CPU readback of private MiniMax TP4 captures; print only aggregate counts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from benchmarks.verify_minimax_companion import verify


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("release", "sealed", "capture", "model"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--rid", nargs="+")
    args = parser.parse_args()
    verify(args.release)
    source = args.release / "tp4_prefill_v2d/multi_produce.py"
    spec = importlib.util.spec_from_file_location("pinned_producer", source)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    sealed = json.loads((args.sealed / "manifest.json").read_bytes())
    data = (args.sealed / "requests.jsonl").read_bytes()
    config = sha((args.model / "config.json").read_bytes())
    if (sha(data) != sealed["workload_sha256"]
            or config != "df6a3668e2de5b8dc0e883e3767495ad17af7e4d69fabe9683088be015fda9ab"
            or any(sha((args.model / k).read_bytes()) != v for k, v in sealed["tokenizer_files"].items())):
        raise ValueError("sealed workload, tokenizer or checkpoint mismatch")
    requests = {row["request_alias"]: row for row in map(json.loads, data.splitlines())}
    ledger = list(map(json.loads, (args.capture / "completed.jsonl").read_bytes().splitlines()))
    entries = {row["rid"]: row for row in ledger}
    chosen = args.rid or list(entries)
    if not chosen or len(ledger) != len(entries) or len(set(chosen)) != len(chosen):
        raise ValueError("empty or duplicate capture selection")
    for rid in chosen:
        if not re.fullmatch(r"tp4-[a-f0-9]{24}", rid):
            raise ValueError("invalid ledger request ID")
        entry = entries[rid]
        folder = args.capture / "requests" / rid
        raw = (folder / "manifest.json").read_bytes()
        m = json.loads(raw)
        ids = requests[m["request_alias"]]["input_ids"]
        response = (folder / "response-private.json").read_bytes()
        if (sha(raw) != entry["manifest_sha256"] or m["model_config_sha256"] != config
                or m["workload_sha256"] != sealed["workload_sha256"] or producer.ids_hash(ids) != m["input_sha256"]
                or rid != "tp4-" + m["input_sha256"][:24] or entry["prompt_tokens"] != len(ids)
                or m["prompt_tokens"] != len(ids) or m["schema"] != "minimax-tp4-prefill-v1"
                or m["main_source_rank_for_tp8"] != [i // 2 for i in range(8)] or m["index_replicas_equal"] is not True
                or sha(response) != m["response_sha256"]
                or json.loads(response)["meta_info"]["output_token_logprobs"][0][1] != m["first_token_id"]
                or producer.validate(folder, ids) != m["files"]):
            raise ValueError("capture binding or payload digest mismatch")
    print(f"Verified {len(chosen)} committed requests, four ranks and 60 layers per request")


if __name__ == "__main__":
    main()
