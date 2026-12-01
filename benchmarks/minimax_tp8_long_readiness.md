# MiniMax TP8 B32 long-wave preparation

## December 1: informative operating points are required

The user explicitly rejected further automatic-vs-random B32 comparisons with both arms at T0. Stop the unfinished A32 resident control and preserve its output. Do not resume these points, the remaining B32 random seeds, or their profiling simply to complete a matrix.

Before a formal selection-benefit measurement, use existing capacity evidence and a short operating-point check to confirm the mechanism is active. Record actual batch, offloaded layers on all ranks, relevant miss/transfer work and queue behavior. If both candidate policies are fully resident, omit the point from selection-benefit experiments and move directly toward the pressure boundary. Keep only a necessary resident control paired to a genuinely informative point. Correctness/startup checks remain short and separate from formal measurement; never force offload and label it automatic.

For the requested curve, x is offered requests/s and y is steady client-observed decode tokens/s. Warmup and drain are excluded; sustained queue growth is overload, not steady performance. Use real offered arrivals. Existing fixed-B32 results are retained as observations, not converted into that curve.

## November 30 execution override

The user skipped the native HiSparse B32 performance arm. The current comparison is automatic per-layer D, randomized layer-order D, and ordinary fully resident A, using the completed same-TP8 capsule. Do not resume B32 from the generic examples below. Numerical qualification remains pending; exploratory clean performance must retain `performance-complete` and the output mismatch evidence.

D32 completed at 34.2119 ms/step with all eight ranks at T0 throughout 512 steps. At this pressure, random ordering cannot demonstrate an eviction-selection benefit. Keep realized state separate from the policy name. A's first attempt was stopped before inference after discovering its launcher did not install the fixed-budget hook. Use the corrected resident launcher, validate all eight actual budget profile/config receipts, and record allocation rounding; an environment variable alone is not evidence that A used the cap.

Freeze one ordered validation wave of 32 distinct real agent requests with input lengths of 16–32 Ki tokens. Keep the sealed wave, validation manifest, checkpoint revision, projection backend and extension hash, and per-arm policy receipts together. TP4 runs supply independent correctness evidence. Formal performance uses TP8 with all eight authorized GPUs. Each rank still stores one local KV head and the K-only index geometry, so TP8 weight sharding does not halve the KV bytes per rank.

Formal performance may start at or after **November 30, 2026, 23:00 Beijing time (UTC+8)**. Check that all eight authorized GPUs are currently idle immediately before launch. Once both conditions hold, start without an additional 20-minute waiting period. TP4 results remain correctness evidence only.

## Before reserving GPUs

1. Prepare `lengths.json`, the ordered length list for the exact sealed wave. Verify the full private input digests and producer manifests with the existing selector. The `["rids"]` list in the launch wave must retain its order. Use the actual 32 lengths when assessing fit.
2. Run the CPU readiness checks. `--gpu-decode-bytes` is the fixed startup profile target. `--gpu-p-bytes` is the separate native resident capture budget. Add `--native-b-summary` only for a measured TP8 B allocation with relevant topology and configuration. The report uses the weakest of its eight rank capacities. A capacity floor that fits leaves admission open for GPU verification.

   ```bash
   python -m benchmarks.minimax_tp8_long_readiness lengths.json \
     --gpu-decode-bytes "$DECODE_BYTES" --gpu-p-bytes "$P_BYTES" \
     --host-budget-bytes "$HOST_BYTES_PER_RANK" --host-ratio "$HOST_RATIO" \
     --disk-free-bytes "$PRIVATE_FREE_BYTES" --d-offloaded 32 --d-offloaded 40
   ```

3. Measure the startup profile and native allocation on the exact TP8 topology once available. Freeze a common decode byte target supported by all eight ranks, and verify the fixed target against each rank's `minimax_kv_budget_profile` and `minimax_kv_budget_config` receipts. Report each arm's actual `device_main_and_index_bytes`, host allocation and token capacities. The profile target and allocated bytes can differ due to page and VMM-chunk rounding. The startup hook accepts a byte target through `MINIMAX_GPU_KV_BUDGET_BYTES`. Leave automatic token sizing enabled. Keep `--mem-fraction`, topology, projection implementation and host ratio fixed across matched runs. Use a separate P capture budget because native resident P holds all main KV on device.
4. Run the normal driver without `--execute` for each planned arm in a fresh directory. This checks seal, model, policy, and argument binding without loading the model. A restore dry run needs an already sealed same-TP8 reference, so do the first CPU gate on the capture path. Verify the startup chain inside the exact kit: inspect which `sitecustomize` resolves with the planned worker PYTHONPATH, including the private teacher probe, then check each worker's actual startup evidence and all-rank fixed-budget profile/config receipts. The native P launcher rebuilds PYTHONPATH from the repository and `--sglang-python` and may drop paths inherited from the shell. An exported singleton flag alone does not prove that the hook installed.

## Produce the TP8 capsule once

Use the existing `benchmarks.minimax_pd_steady --arm ref --capture-native-tp8 --execute` entry with the frozen wave and eight devices. TP4 producer manifests may serve as sealed-input selectors for this command. The native TP8 generation computes a fresh P boundary and captures same-rank K, V, and index K for all 60 layers. Use those TP8 payloads and boundary tokens on restore. A TP4 capsule has different rank-local head/shard identity and cannot qualify a TP8 receiver by duplication or repacking without independent same-TP8 validation.

The capture submits the whole frozen wave through the ordinary native scheduler. It supports chunked pure extends, and its plan records the reference as ordinary TP8 generation. The reference does not certify concurrent native resident decode at the formal batch or serve as a timed control. Check actual native chunking and scheduling in the worker log. The capsule recorder rejects incomplete or mixed decode/prefill row spans and seals contiguous chunk ranges per rank and request. `--capture-prefill-chunk 8192` is an explicit TP8 capture-only override. The default remains 2048. An 8192-token chunk can reduce the chunk and file counts by up to fourfold, subject to actual scheduler packing and workspace fit. If workspace OOM occurs, preserve that attempt and retry with 4096 in a fresh run directory, using the same sealed input. The decode command never takes this override.

Raw capsule payload is exactly `sum(prompt_lengths) × 46,080 × 8` bytes, about 180–360 GiB across this length range. Reserve additional space for filesystem metadata, checksums, and logs. Each extend chunk currently performs 60 layer-wise GPU gathers and synchronous CPU copies per request/rank, then writes one private file per layer and a chunk receipt. Additional chunks multiply the file count. Use a fast private filesystem visible to the worker processes and keep the capsule in place for all receivers. Choose the largest stable pure-prefill chunk for the real node, balancing metadata traffic and transient prefill workspace. Avoid changing capture order or payload layout to disguise missing receipts. P execution and all payload mapping/readbacks stay outside the formal decode timing window.

## Restore and run

Use `benchmarks.minimax_pd_steady` with the same wave, `--restore-native-tp8 --reference "$REF"`, distinct output directories, eight devices and `--execute`. B is the native HiSparse comparison. D is steady with the frozen policy. E, if run, is reported separately as smooth. For D/E pass the appropriate `--elastic-config` and `--config-pair`. Require all 32 actual requests on the full B32 decode Graph in each rank's receipts, an unmodified 512-step decode budget, verified same-rank imports, and a clean timing report. A startup or admission failure remains a failure for this exact wave. Compare any automatically changing placement separately from fixed-count sensitivity runs.

The legacy TP8 teacher and fixed-native diagnostic wrappers require B8. The current harness has an explicit TP8 mode at the sealed batch size. Run B twice and D once with the same teacher source, then compare B/B and B/D at the early and late probes through D512. The native selector's ordered logical Top-K, full-vocabulary logits, Graph input and KV tail receipts are checked independently. The current teacher report does not capture ordered logical IDs at the final attention consumer. The extra consumption check can strengthen this evidence separately. Keep raw diagnostics private. TP8 B32 has CPU coverage and still awaits GPU validation. A native free-running suffix mismatch must be retained separately from the fixed-prefix measurements.

### Executable launch templates

Set the path and numeric variables from the frozen run plan. `SELECTOR_CAPTURE` is the parent of the verified producer manifests for the chosen wave, `WAVE` contains its ordered validation RIDs, `SEALED` stores the original sealed prompts, and `D_PAIR` is the receipt matching `D_CONFIG`. `PRIVATE` is a fresh run root on private storage. Use the same pinned projection binary, authorized GPU order, topology, and singleton startup chain in all three phases.

```bash
umask 077
unset MM_TP4_TEACHER_CONFIG MM_TEACHER_CONFIG MM_SGL_MISS_AUDIT MM_SGL_NATIVE_SELECTION
unset MM_STEADY_RESIDENCY MM_LAYER_PROFILE_CONFIG HISPARSE_PD_NSYS_RANGE
COMMON=(--release "$RELEASE" --capture "$SELECTOR_CAPTURE" --model "$MODEL"
        --sealed "$SEALED" --sglang-python "$SGLANG_PYTHON" --wave-json "$WAVE"
        --devices "$DEVICES_TP8" --mem-fraction "$MEM_FRACTION" --steps 256
        --sm80-marlin-projections "$MARLIN_SO")
REF="$PRIVATE/native-p"; B_TEACH="$PRIVATE/B-teacher"
B_REPEAT="$PRIVATE/B-teacher-repeat"; D_TEACH="$PRIVATE/D-teacher"
RESTORE=(--restore-native-tp8 --reference "$REF" --host-ratio "$HOST_RATIO"
         --host-budget-gib-per-rank "$HOST_GIB_PER_RANK")
POLICY=(--elastic-config "$D_CONFIG" --config-pair "$D_PAIR")
```

Generate a frozen automatic policy with `minimax_policy_pair --pressure-only --baseline-index-vmm`. For the same-T fixed study use `--fixed-level N --fixed-batch-diagnostic --baseline-index-vmm` on a separate pair for the same wave. Include the same `--heldout-wave`, `--host-ratio`, `--host-budget-gib-per-rank`, and `--mem-fraction` as the decoder. This explicitly preserves the previously tested joint index pool, resident fused store and disabled resident write-through. Leave newer optimizations off unless their exact configurations have independent correctness receipts.

1. Capture a native TP8 P capsule and reference continuation. The ordinary resident launcher sizes its P allocation from the native profile and common memory fraction. Set the record-only startup flag to log the native profile return value and resolved pool configuration with structured world rank. The native profile can already include a cross-rank reduction. These are P observations and must be confirmed by each D arm's budget receipts. Keep the formal decoder's fixed budget out of this phase. This arm rejects `--host-ratio`.

   ```bash
   env -u MINIMAX_GPU_KV_BUDGET_BYTES MINIMAX_RECORD_KV_PROFILE=1 \
     python -m benchmarks.minimax_pd_steady \
     "${COMMON[@]}" --arm ref --capture-native-tp8 --capture-prefill-chunk 8192 \
     --out "$REF" --port 31131 --execute
   ```

2. Compare B/D with the exact same TP8 capsule and forced prefix. Use the fixed byte target measured as feasible on all eight ranks. `compare` returns a nonzero status if the strict gate fails.

   ```bash
   unset MINIMAX_RECORD_KV_PROFILE
   export MINIMAX_GPU_KV_BUDGET_BYTES="$DECODE_BYTES"
   TEACH=(--teacher-tp8 --teacher-from "$REF" --teacher-probes 1,33,96,192,256,384,512
          --teacher-graph-input-proof --teacher-kv-tail-proof)
   python -m benchmarks.minimax_tp4_teacher "${TEACH[@]}" "${COMMON[@]}" \
     "${RESTORE[@]}" --arm B --out "$B_TEACH" --port 31132 --execute
   python -m benchmarks.minimax_tp4_teacher "${TEACH[@]}" "${COMMON[@]}" \
     "${RESTORE[@]}" --arm B --out "$B_REPEAT" --port 31137 --execute
   python -m benchmarks.minimax_tp4_teacher "${TEACH[@]}" "${COMMON[@]}" \
     "${RESTORE[@]}" "${POLICY[@]}" --arm D --out "$D_TEACH" --port 31133 --execute
   python -m benchmarks.minimax_tp4_teacher compare \
     --baseline "$B_TEACH" --repeat "$B_REPEAT" --candidate "$D_TEACH" \
     --out "$PRIVATE/teacher-gate.json"
   ```

   Inspect both `native_repeat.passed` and `strict_candidate.passed`, and require attested execution for both comparisons. The CLI exit status reflects the strict candidate gate and does not enforce a passing native repeat. If that repeat is unstable, retain the evidence and hold formal qualification. These diagnostics run outside clean timing.

3. Run the clean B and D measurements with the same budget and native input. Leave the teacher, miss, and profiling probes unset. Keep the same fixed context constraint if the preflight froze one. Run E through its separate policy and report it separately.

   ```bash
   python -m benchmarks.minimax_pd_steady "${COMMON[@]}" "${RESTORE[@]}" \
     --arm B --out "$PRIVATE/B-clean" --port 31134 --execute
   python -m benchmarks.minimax_pd_steady "${COMMON[@]}" "${RESTORE[@]}" "${POLICY[@]}" \
     --arm D --out "$PRIVATE/D-clean" --port 31135 --execute
   ```

The wave determines actual batch size. Before execution, inspect `plan.json` for the exact full decode Graph bucket and absence of `--max-total-tokens` and `--disable-overlap-schedule`. After execution, require the eight rank receipts, real ordered batch, verified prompt imports, 512 decode outputs and teacher `execution.status: attested` for the fixed budget claim. Verify the fixed byte target on all eight ranks of B, D and each randomized arm. Check actual main-plus-index GPU and pinned-host allocation on each rank. Record page or chunk rounding differences and qualify an exact equal-allocation comparison only when the physical byte receipts match. Confirm the same actual Graph bucket and native overlap across comparable arms.

If automatic B32 keeps D fully resident or offloads only a few layers, report the observed placement and its pressure. A forced T32 or T40 run is a fixed-count diagnostic. Use a separately frozen B48 wave to test higher automatic pressure if the B48 preflight permits it.

### Random steady controls

Generate the three predeclared seed pairs from the exact learned-order D/E pair for this wave. The generator shuffles only the switchable layer order without replacement. It preserves the group sizes, pinned-resident and always-offloaded layers, controller, profile and resource contract. Run D for all three seeds, and report them all. In the fixed-level study, compare learned and random D at the same offloaded layer count. In automatic admission, preserve the controller and report each seed's realized layer counts and admission separately.

```bash
python -m benchmarks.minimax_random_residency --pair "$D_PAIR" \
  --d-config "$D_CONFIG" --e-config "$E_CONFIG" --out "$PRIVATE/random-policy"
for seed in 20261130 20261131 20261132; do
  RANDOM_POLICY="$PRIVATE/random-policy/seed-$seed"
  R_POLICY=(--elastic-config "$RANDOM_POLICY/D.json" --config-pair "$RANDOM_POLICY/pair.json")
  R_TEACH="$PRIVATE/D-random-$seed-teacher"
  if ! python -m benchmarks.minimax_tp4_teacher "${TEACH[@]}" "${COMMON[@]}" \
    "${RESTORE[@]}" "${R_POLICY[@]}" --arm D --out "$R_TEACH" --port 31136 --execute ||
    ! python -m benchmarks.minimax_tp4_teacher compare --baseline "$B_TEACH" \
    --repeat "$B_REPEAT" --candidate "$R_TEACH" --out "$PRIVATE/random-$seed-gate.json"; then
    printf 'Random D seed %s did not pass its teacher check. Preserve its receipt.\n' "$seed" >&2
    continue
  fi
  if ! python -m benchmarks.minimax_pd_steady "${COMMON[@]}" "${RESTORE[@]}" "${R_POLICY[@]}" \
    --arm D --out "$PRIVATE/D-random-$seed" --port 31136 --execute; then
    printf 'Random D seed %s did not complete. Preserve its receipt.\n' "$seed" >&2
  fi
done
```

Before running formal random controls, apply the same launch-time, live eight-GPU, budget and Graph/overlap checks as clean B/D. Keep each run's outcome and policy receipt. A failed launch or admission is part of that seed's outcome.

### Optional higher-pressure B48 preparation

Keep B48 as a separate validated wave. In the private `wave-b48.json`, set `split` to `validation` and `rids` to the exact ordered list of 48 real selector RIDs. Preserve the frozen B32 prefix and append 16 previously held-out distinct requests from the same validated source using a predeclared order. Write the same order into `lengths-b48.json`. Freeze a new D/E pair bound to this wave digest and generate any random controls from that pair. Associate a new TP8 capsule and result root with B48. B32 and B48 wave hashes differ.

Pass `--batch 48` to the readiness script and use the exact private lengths. The prepared metadata contains 48 prompts of 24,695–29,054 tokens, totaling 1,329,178 tokens. With 512 decode steps and page rounding, it requires 1,357,056 logical rows and 202,752 padded hot rows. The estimated raw TP8 capsule payload is 489,988,177,920 bytes before filesystem overhead.

| CPU capacity calculation | Bytes | Scope |
| --- | ---: | --- |
| Native P resident through full decode | 62,539,038,720 | Per rank, hypothetical full resident batch |
| Stock B GPU, host ratio 4 | 31,272,468,480 | Per rank, profiled pool payload before guard pages |
| Stock B pinned host, host ratio 4 | 41,696,624,640 | Per rank, pool payload floor |
| Fixed D with 32 offloaded layers | 43,626,921,984 | Per rank, index plus resident and hot main KV floor |
| Fixed D with 40 offloaded layers | 38,898,892,800 | Per rank, index plus resident and hot main KV floor |

Check pinned-memory availability per NUMA node as well as total host capacity. These are CPU lower bounds from the prepared lengths. TP8 P capture, B48 admission, realized steady residency and performance remain unverified.
