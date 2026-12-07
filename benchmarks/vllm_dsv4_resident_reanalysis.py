"""Reanalyze saved V4 B1 resident qualification evidence without a model run."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from benchmarks.project_open_swe import token_hash
from benchmarks.vllm_dsv4_b1 import certify
from benchmarks.vllm_hma_wave import runtime_evidence, verify
from benchmarks.vllm_hma_wave_timing import compare_outputs, output_summary


def reanalyze(resident, cohort, reference):
    sources = {}

    def load(path):
        data = path.read_bytes()
        sources[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    def read(path):
        return json.loads(load(path))

    sealed, = read(cohort)
    capture = Path(sealed["capture"]).resolve(strict=True)
    if Path(sealed["reference"]).resolve(strict=True) != reference:
        raise ValueError("explicit reference differs from saved cohort")
    job = read(capture / "job.json")
    proof = read(capture / "complete.json")
    ref = read(reference)
    ids = read(Path(sealed["input_ids"]))
    key = token_hash(ids)
    boundary = proof["first_token"]
    tp = job["tp"]
    if (tp not in (4, 8) or job["prompt_tokens"] != len(ids)
            or job["input_ids_sha256"] != key or capture.name != key
            or proof["tp"] != tp or proof["input_sha256"] != key
            or ref["input_ids_sha256"] != key or len(ref["tokens"]) != 513
            or ref["tokens"][0] != boundary or ref["output_policy"] != "fixed-512"
            or ref["budget"] != 512 or ref["finish_reason"] != "length"
            or ref["ignore_eos"] is not True):
        raise ValueError("P capture and fixed-512 reference disagree")
    receipt_paths = [capture / f"rank-{rank}/receipt.json" for rank in range(tp)]
    for rank, path in enumerate(receipt_paths):
        receipt = read(path)
        if receipt["rank"] != rank or receipt["identity"]["tp"] != tp:
            raise ValueError("P receipt rank or TP does not match the capture")
    if ref["rank_receipt_sha256"] != [sources[str(path)] for path in receipt_paths]:
        raise ValueError("P reference differs from saved rank receipts")

    wave = read(resident / "wave.json")
    entry, = wave
    if ((entry["sha"], entry["length"], entry["first"]) != (key, len(ids), boundary)
            or entry.get("tp", 8) != tp
            or Path(entry["capture"]).resolve(strict=True) != capture
            or "reference" in entry and Path(entry["reference"]).resolve(strict=True) != reference):
        raise ValueError("saved resident wave differs from P capture")
    plan = read(resident / "timing-plan.json")
    if (plan["mode"] != "qualify" or plan["warm"] != 32
            or type(plan["steps"]) is not int or plan["steps"] < 1
            or plan["output_policy"] != "fixed-512" or plan["terminal"]):
        raise ValueError("wrong saved resident qualification plan")
    choice, = read(resident / "private-client-outputs.json")
    tokens = choice["token_ids"]
    if (type(choice["index"]) is not int or choice["index"] != 0
            or not isinstance(tokens, list) or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("malformed saved D response")
    comparison = output_summary(compare_outputs([tokens], [ref["tokens"]]))
    previous_check = resident / "reference-check.json"
    if previous_check.exists() and read(previous_check) != comparison["per_request"]:
        raise ValueError("saved reference check disagrees with reanalysis")

    evidence_paths = []
    for rank in range(tp):
        evidence_paths.extend(resident.glob(f"import-*-{rank}.json"))
        evidence_paths.extend(resident / filename for filename in (
            f"graph-{rank}.jsonl", f"runtime-{rank}.json"))
    for path in sorted(evidence_paths):
        load(path)
    evidence = verify(resident, wave, tp=tp)
    runtime = runtime_evidence(resident, tp)
    certify(dict(**evidence, mode=plan["mode"], max_tokens=ref["budget"],
                 ignore_eos=ref["ignore_eos"], completions=[
                     dict(decode_tokens=tokens, finish=choice["finish_reason"])]), "resident", tp)
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest
           for path, digest in sources.items()):
        raise ValueError("saved inputs changed during reanalysis")
    auxiliary = ref.get("auxiliary_check", {})
    return dict(
        analysis="saved-resident-b1-qualification",
        capture_and_graph_verified=True,
        output_consistency_pending=(not comparison["exact_match"] or auxiliary.get("passed") is False),
        mode=plan["mode"],
        timing_plan=plan,
        output_policy=plan["output_policy"],
        input_sha256=key,
        suffix_sha256=token_hash(tokens),
        finish=choice["finish_reason"],
        max_tokens=ref["budget"],
        ignore_eos=ref["ignore_eos"],
        output_comparison=comparison,
        producer_auxiliary_check_passed=auxiliary.get("passed"),
        resolved_runtime=runtime,
        source_sha256=sources,
        **evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("resident", "cohort", "reference", "out"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = reanalyze(args.resident.resolve(), args.cohort.resolve(),
                       args.reference.resolve(strict=True))
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
