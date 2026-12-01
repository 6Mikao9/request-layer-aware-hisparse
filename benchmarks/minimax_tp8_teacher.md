# MiniMax TP8 matched-prefix diagnostic

Use an existing private same-TP8 reference produced with --capture-native-tp8 and the exact frozen COMMON arguments, wave, resource budgets and D/E policy pair from the original run. Start each diagnostic as a separate process. The A repeat must use a different output directory and the same configuration. Data contain full vocabulary scores, selected logical blocks, token IDs and private request identifiers. Provision private disk space of at least 512 × 8 × vocabulary size × actual logit element bytes per run, plus eight ranks of selection tensors and filesystem overhead.

~~~bash
for dest in teach-A1 teach-A2; do
  python -m benchmarks.minimax_tp8_teacher "${COMMON[@]}" --arm A --restore-native-tp8 --reference "$REF" --out "$PRIVATE/$dest" --execute
done
python -m benchmarks.minimax_tp8_teacher "${COMMON[@]}" --arm B --restore-native-tp8 --reference "$REF" --out "$PRIVATE/teach-B" --execute
# For D/E, add the same frozen --elastic-config and --config-pair options used for their clean runs.
python -m benchmarks.minimax_tp8_teacher compare --baseline "$PRIVATE/teach-A1" --repeat "$PRIVATE/teach-A2" --candidate "$PRIVATE/teach-B" --out "$PRIVATE/B-teacher.jsonl"
~~~

The native sampler first produces its own greedy IDs on each rank. The diagnostic records these and supplies the chosen teacher token before the native ngram/watermark update and next scheduler step. The next real full-graph forward must consume that token in the expected B8 row and position. Comparison checks the true P token, all held-out IDs, identical capsule, 512 consecutive same-prefix D steps, eight native greedy choices across ranks, and the complete finite vocabulary. Native rank-zero scores are compared in FP64 without recentering. The ordered per-request logits record includes both top-two token IDs, both top1–top2 gaps, raw maximum absolute and RMS error. If baseline margin exceeds twice the maximum logit error, a distinct candidate argmax is mathematically impossible for that row. Rows near the decision boundary deserve individual review.

The sparse hook records the actual logical top-k blocks immediately before physical remapping. Each of 60 layers writes its own persistent tensor during graph replay. The diagnostic clears those tensors before each forward and rejects incomplete graphs. Reports identify rank, layer, request, and the number of logical blocks present only on either side. A changed physical order or padding with equal valid sets appears as zero removals and additions. The complete ordered tensors remain on private disk. The model-selected logical set alone cannot certify the contents of a physical cache row.

The A1/A2 repeat measures observed numerical variability with the same code and data. A single repeat cannot establish a population tolerance. The report retains candidate deviations beyond that observed repeat and all unforced top1 differences. Use the free-running reports alongside it to study compounded drift. Diagnostic processes publish teacher-complete.json, exclude forced-output hashes from accuracy claims, and produce no clean timing certificate. A100 operation remains unverified until the real process returns all rank and layer evidence.

### Localize the first divergent token with two diagnostic processes

If the existing fixed-B8 native and free-running A outputs differ, first use minimax_tp8_fixed_native compare on the two existing directories. A difference after the first divergent token of a request already has different input history. A P token mismatch or a failed byte-readback calls for a transport investigation before any logits rerun.

For matching P and apparently correct KV, choose the earliest divergent ordinal and optionally its predecessor, for example:

~~~bash
export MM_TEACHER_STEPS=1,4,5
python -m benchmarks.minimax_tp8_native_logits "${COMMON[@]}" --out "$PRIVATE/native-probe" --execute
python -m benchmarks.minimax_tp8_teacher "${COMMON[@]}" --arm A --restore-native-tp8 --reference "$PRIVATE/native-probe" --out "$PRIVATE/A-probe" --execute
python -m benchmarks.minimax_tp8_native_logits compare --native "$PRIVATE/native-probe" --imported "$PRIVATE/A-probe" --out "$PRIVATE/native-A.jsonl"
~~~

The first process runs ordinary resident fixed B8, records its actual logits and selections, creates a new same-run P capsule, and returns the original sampler output throughout. A restores that exact new capsule and consumes the recorded natural history. Each process still executes all 512 D forwards and samples to preserve the existing shape and request semantics. Only selected ordinals copy the full vocabulary, selections and natural choices to disk. Each probe ordinal requires matching full-vocabulary bytes and dtype across all eight ranks within one process. Equal argmax across ranks alone is insufficient. Rank-local selected blocks remain separately comparable across processes. Run an A repeat if attributing small differences to baseline variability; compare B/D/E to the same imported A afterward.
