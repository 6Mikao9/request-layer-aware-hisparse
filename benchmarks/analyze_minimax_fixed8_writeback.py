"""Verify the combined writeback switches against their fixed TP8 B32 T8 source run."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from benchmarks.analyze_minimax_fixed8_calibration import (
    BATCH, STEPS, TARGET_BYTES, TP, WARM, _model_args, _policy, _private_outputs,
    _read, _require, _run, _suffix_comparison,
)
from runtime.elastic_config import parse


FLAGS = ("allocated_host_writeback", "batched_writeback")
SCOPE = "previous-token writeback; no ingress quota, selection or cost changes"


def _without_writeback(config):
    result = deepcopy(config)
    features = result.get("features", {})
    for key in FLAGS:
        features.pop(key, None)
    if not features:
        result.pop("features", None)
    return result


def _ablation(base_dir, candidate_dir):
    policies = [_policy(directory, 1) for directory in (base_dir, candidate_dir)]
    base, candidate = (policy[0] for policy in policies)
    record = candidate["engineering_ablation"]
    _require(record == dict(source_pair_sha256=policies[0][1], scope=SCOPE,
                            changes={arm: {"only_changed_features": list(FLAGS)} for arm in ("D", "E")})
             and "engineering_ablation" not in base,
             "engineering writeback receipt does not bind the original T8 pair")
    _require({key: value for key, value in candidate.items() if key not in ("configs", "engineering_ablation")}
             == {key: value for key, value in base.items() if key != "configs"},
             "fixed pair changed outside the writeback receipt and config hashes")
    for arm, mode in (("D", "steady"), ("E", "smooth")):
        old, old_sha = _read(base_dir / f"{arm}.json")
        new, new_sha = _read(candidate_dir / f"{arm}.json")
        left, right = (parse(config).resolve(range(60)) for config in (old, new))
        _require((left.model, right.model, left.mode, right.mode) == ("minimax_m3", "minimax_m3", mode, mode)
                 and base["configs"][arm] == dict(file_sha256=old_sha, resolved_sha256=left.digest)
                 and candidate["configs"][arm] == dict(file_sha256=new_sha, resolved_sha256=right.digest)
                 and all(not left.feature(key) and right.feature(key) for key in FLAGS)
                 and _without_writeback(old) == _without_writeback(new),
                 f"{arm} config is not the exact two-switch writeback ablation")
    return policies


def analyze(base_run, candidate_run, base_policy, candidate_policy, *, target_bytes=TARGET_BYTES):
    policies = _ablation(base_policy, candidate_policy)
    layers = sorted(policies[0][2].offloaded(1))
    _require(layers == sorted(policies[1][2].offloaded(1)), "offloaded layer set changed")
    reports, sources = zip(*(_run(directory, policy, 1, layers, target_bytes)
                             for directory, policy in zip((base_run, candidate_run), policies, strict=True)))
    (old_summary, old_plan, old_lengths), (new_summary, new_plan, new_lengths) = sources
    _require(old_lengths == new_lengths and all(old_summary[key] == new_summary[key] for key in (
        "identity", "tp8_capsule_sha256", "rank_gpu_uuids",
    )) and all(old_plan.get(key) == new_plan.get(key) for key in (
        "bounds", "stream", "allow_output_differences", "requested_projection_backend", "marlin_extension_sha256",
    )) and _model_args(old_plan) == _model_args(new_plan)
             and reports[0]["private_wave_sha256"] == reports[1]["private_wave_sha256"],
             "T8 and T8-WB differ in the sealed wave, hardware, projection or launch arguments")
    _require(reports[0]["capacity"] == reports[1]["capacity"],
             "T8 and T8-WB actual per-rank pool bytes or active row counts differ")

    before, after = (summary["outputs"] for summary in (old_summary, new_summary))
    suffix = _suffix_comparison(before, after, _private_outputs(base_run, before),
                                _private_outputs(candidate_run, after))
    _require(not suffix["differing_decode_suffixes"] or suffix["first_divergence_by_decode_ordinal"] is not None,
             "private output evidence is required to report first divergence")

    timings = {}
    for clock in ("cuda", "host"):
        old, new = (row["clocks"][clock]["slowest_rank_step_ms"] for row in reports)
        timings[clock] = dict(t8_step_ms=old, t8_wb_step_ms=new, t8_wb_minus_t8_ms=new-old,
                              t8_wb_over_t8=new/old, fractional_change=(new-old)/old)
    return dict(
        schema="minimax-fixed8-writeback-ablation-v1", tp_size=TP, batch=BATCH,
        ordinals=[WARM + 1, WARM + STEPS], gpu_kv_target_bytes=target_bytes,
        wave_identity_sha256=old_summary["identity"], capsule_sha256=old_summary["tp8_capsule_sha256"],
        writeback_features_enabled_together=list(FLAGS), offloaded_layers=layers,
        slowest_rank_step=timings, actual_equal_pool_capacity=reports[0]["capacity"],
        policy_pair_sha256=dict(zip(("T8", "T8-WB"), [policy[1] for policy in policies], strict=True)),
        summary_sha256=dict(zip(("T8", "T8-WB"), [row["summary_sha256"] for row in reports], strict=True)),
        cross_arm_suffix_comparison=suffix,
        native_reference_output_consistency=dict(zip(("T8", "T8-WB"),
                                                   [row["output_consistency"] for row in reports], strict=True)),
        scope="One fixed wave per arm. No confidence interval or automatic-serving throughput.",
        attribution="Combined switch effect; individual feature contributions are not identified.",
        logit_parity_measured=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("t8-run", "writeback-run", "t8-policy", "writeback-policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=TARGET_BYTES)
    args = parser.parse_args()
    print(json.dumps(analyze(args.t8_run, args.writeback_run, args.t8_policy, args.writeback_policy,
                             target_bytes=args.target_bytes), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
