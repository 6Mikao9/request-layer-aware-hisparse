"""Prepare independent held-out MiniMax P artifacts using the validated TP4 producer."""
import argparse
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


PRODUCER_SHA_LF = "bf89759ea7c29d36f08211461517ca5d32ed52057739067c084edf78a31f3c1d"
GRAPH_BUNDLE_SHA = "64d5c56de9a291caf47a4fa7e59b54cf5f9bbea465f57adea9538ad4c00c39c4"
DEFAULT_BINS = ((24, 32, 64), (8, 12, 32), (48, 64, 16))


def length_bin(value):
    try:
        low, high, count = map(int, value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected LOW:HIGH:COUNT in Ki tokens") from exc
    if not (0 < low < high and count > 0):
        raise argparse.ArgumentTypeError("require 0 < LOW < HIGH and a positive COUNT")
    return low, high, count


def choose(rows, existing, bins=DEFAULT_BINS, interleave=False):
    seen = set()
    input_hashes = set(existing)
    groups = []
    for low, high, count in bins:
        group = []
        groups.append(group)
        for row in rows:
            n = len(row["input_ids"])
            if row["split"] != "validation" or not low * 1024 <= n < high * 1024:
                continue
            if row["source_tag"] in seen:
                continue
            rid = hashlib.sha256(json.dumps(row["input_ids"], separators=(",", ":")).encode()).hexdigest()
            if rid in input_hashes:
                seen.add(row["source_tag"])
                continue
            seen.add(row["source_tag"])
            input_hashes.add(rid)
            group.append(row)
            if len(group) == count:
                break
    if interleave:
        return [row for batch in zip_longest(*groups) for row in batch if row is not None]
    return [row for group in groups for row in group]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "sealed", "model", "run"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--prior", type=Path, action="append", default=[])
    p.add_argument("--bin", type=length_bin, action="append", dest="bins",
                   help="LOW:HIGH:COUNT in Ki tokens, repeatable, upper bound exclusive")
    p.add_argument("--interleave", action="store_true", help="alternate length bins in capture order")
    a = p.parse_args()
    bins = a.bins or DEFAULT_BINS
    os.umask(0o077)
    work = a.run.resolve()
    work.mkdir(parents=True, exist_ok=False)
    bundle = a.release / "minimax-native-pd-waves-v5.tar.gz"
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != GRAPH_BUNDLE_SHA:
        raise ValueError("unexpected TP4 graph helper bundle")
    graph = work / "graph"
    with tarfile.open(bundle) as archive:
        archive.extractall(graph, filter="data")
    sys.path.insert(0, str(graph))
    from native_graph_runner import read_rows
    rows, manifest = read_rows(a.sealed, 2**62)
    existing = set()
    for root in a.prior:
        for item in (root / "completed.jsonl").read_text().splitlines():
            receipt = json.loads(item)
            payload = (root / "requests" / receipt["rid"] / "manifest.json").read_bytes()
            if hashlib.sha256(payload).hexdigest() != receipt["manifest_sha256"]:
                raise ValueError("previous capture manifest digest mismatch")
            previous = json.loads(payload)
            if previous["workload_sha256"] == manifest["workload_sha256"]:
                existing.add(previous["input_sha256"])
    selected = choose(rows, existing, bins, a.interleave)
    if not selected:
        raise ValueError("no uncaptured validation request in the requested bins")
    selection = work / "selection.json"
    selection.write_text(json.dumps({"workload_sha256": manifest["workload_sha256"],
                                     "aliases": [r["request_alias"] for r in selected]}))
    (work / "plan.json").write_text(json.dumps({
        "stage": "private_prefill_only", "tp": 4, "split": "validation",
        "requested_bins_kibinary_low_high_count": bins, "selected_count": len(selected),
        "interleaved_bins": a.interleave,
        "input_lengths": [len(r["input_ids"]) for r in selected],
        "prior_unique_inputs": len(existing), "source_producer_sha256_lf": PRODUCER_SHA_LF}))
    helpers = work / "producer"
    shutil.copytree(a.release / "tp4_prefill_v2d", helpers)
    path = helpers / "multi_produce.py"
    text = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(text).hexdigest() != PRODUCER_SHA_LF:
        raise ValueError("unexpected producer source")
    source = text.decode()
    edits = {
        'r.get("split")=="train"': 'r.get("split")=="validation"',
        '                    with urlopen(url+"/health",timeout=2):break': (
            '                    with urlopen(url+"/server_info",timeout=10) as response:\n'
            '                        capacity = json.load(response)["max_total_num_tokens"]\n'
            '                    if capacity < max(len(r["input_ids"]) for r in selected):\n'
            '                        raise RuntimeError("resident prefill pool cannot fit longest selected input")\n'
            '                    break'
        ),
        "            for row in selected:\n": (
            "            for row in selected:\n"
            "                if (a.out.parent / 'STOP_AFTER_CURRENT').exists():\n"
            "                    break\n"),
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError("unexpected selection or request loop")
        source = source.replace(old, new)
    path.write_text(source, encoding="utf8")
    subprocess.run([sys.executable, "-B", str(path), "--sealed", str(a.sealed), "--model", str(a.model),
                    "--graph", str(graph), "--out", str(work / "export"), "--selection", str(selection),
                    "--limit", str(len(selected)), "--disk-reserve-gib", "64"], check=True)


if __name__ == "__main__":
    main()
