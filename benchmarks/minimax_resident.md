## MiniMax TP8 resident decode from a TP4 file wave

Use the same sealed TP4 producer ledger, private inputs, model, pinned SGLang tree and eight ordered producer request IDs for each arm. The B8 wave selector JSON contains `split` (the sealed label `validation` or `train`) and `rids`. Select eight distinct issues in a single supported input-length bucket, each longer than 4,096 tokens. The resident arm uses the ordinary sparse-attention main K/V and index K device caches and the stock allocator. It disables HiSparse at worker launch. Its cache capacity comes from native HBM profiling.

```bash
COMMON=(--release "$RELEASE" --capture "$TP4_CAPTURE" --sealed "$SEALED" --model "$MODEL_PATH"
        --sglang-python "$SGLANG_PYTHON" --devices 0,1,2,3,4,5,6,7 --mem-fraction .94
        --wave-json "$WAVE_JSON" --overlap)
python -m benchmarks.virtual_pd_minimax_b8 "${COMMON[@]}" --stock --out "$PRIVATE/stock-b8" --execute
python -m benchmarks.virtual_pd_minimax_b8 "${COMMON[@]}" --resident --out "$PRIVATE/resident-b8" \
  --reference "$PRIVATE/stock-b8" --execute
```

The receiver verifies each signed TP4 chunk and restores it to the native TP8 row table (source main shard `tp_rank // 2`, replicated index K). Its readback covers all 60 layers and all prompt positions, including a partial last page. The ordinary PD commit uses the producer's verified first token and logprob. Compare the full eight-token greedy sequence, including the seven-token decode suffix, using the same capture ledger. A pass produces `complete.json` with `enable_hisparse=false`, 64 rank/request import receipts, evidence for native overlap and every returned B8 full graph, and `stock-comparison.json` with 64 matching token IDs. These are correctness runs with import readback. The HTTP wall time includes audit overhead.

For the source-level CPU test, set `MINIMAX_RELEASE_INSPECTION` to the extracted research release directory containing `tp8_import_graph_b8_v1` and `tp8_file_consumer_v1/overlay`, then run `OMP_NUM_THREADS=1 python -m unittest benchmarks.test_minimax_resident benchmarks.test_minimax_overlap`.

### A100 placement for the TP4 producer

On the measured host, allocate GPUs 0–3 to the TP4 producer. Add these options to its existing Docker launch before the image name:

```bash
--gpus '"device=0,1,2,3"' --cpuset-cpus=0-31,64-95 --cpuset-mems=0
```

With the default private cgroup namespace on cgroup v2, run the following inside the producer container before loading weights and again after allocating and touching the host buffers. Save both snapshots with the run:

```bash
cat /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/cpuset.mems.effective
cat /sys/fs/cgroup/memory.numa_stat
```

Expect effective CPUs `0-31,64-95` and memory node `0`. Compare the `anon` bytes by node before and after allocation. The host-buffer growth should appear on N0. File-cache charges can predate the measurement. With a host cgroup namespace, use the container process's cgroup-v2 path from `/proc/self/cgroup` under `/sys/fs/cgroup`.

For TP8 decode, record `nvidia-smi topo -m` and the rank-to-physical-GPU mapping first. Place ranks on GPUs 0–3 and 4–7 according to their respective CPU and memory locality, and check each worker's `Cpus_allowed_list`, `Mems_allowed_list` and `numa_maps`. The TP4 N0-only Docker mask must never be applied to the entire eight-GPU container.

### Variable-B matched pure-decode performance run

Use one JSON selector per wave, for example `{"split":"validation","rids":["tp4-…","tp4-…"]}`, substituting complete producer IDs from the same sealed bucket. The list length sets B. Supply as many distinct sealed examples as needed. Native admission and the observed exact graph bucket determine whether that B passes. Use a fresh private output directory for each arm and repeat. Inside the TP8 Linux container the supplied GPU indices must identify all eight participating boards in `nvidia-smi`. The clock sampler requires `nvidia-smi` and GNU `stdbuf`.

```bash
PAIR="$PRIVATE/policy-pair"
python -m benchmarks.minimax_policy_pair --heldout-wave "$WAVE_JSON" --out "$PAIR" \
  --slo-ms 60 --group-size 8 --initial-level 0 --interval-steps 8 --dwell-steps 512
COMMON=(--release "$RELEASE" --capture "$TP4_CAPTURE" --sealed "$SEALED"
        --model "$MODEL_PATH" --sglang-python "$SGLANG_PYTHON" --wave-json "$WAVE_JSON"
        --devices 0,1,2,3,4,5,6,7 --mem-fraction .94 --steps 256 --stream)
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm ref --out "$PRIVATE/ref" --execute
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm A --out "$PRIVATE/A" --reference "$PRIVATE/ref" --execute
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm B --out "$PRIVATE/B" --reference "$PRIVATE/A" --execute
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm D --out "$PRIVATE/D" --reference "$PRIVATE/A" \
  --config-pair "$PAIR/pair.json" --elastic-config "$PAIR/D.json" --execute
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm E --out "$PRIVATE/E" --reference "$PRIVATE/A" \
  --config-pair "$PAIR/pair.json" --elastic-config "$PAIR/E.json" --execute
```

A uses the native resident main and index pools. B uses stock HiSparse. D and E load the PR steady and smooth configurations. All arms use native HBM profiling with no explicit total-token cap. B/D/E omit the diagnostic release's ratio override. Pinned SGLang selects ratio 2 in srt/mem_cache/sparsity/factory.py at line 81. The logical and index spaces scale with this ratio. The two capacity receipts report each worker's measured pool rows and bytes just before and after decode. For D/E the physical main byte count comes from VMM handles. Compare active hot/logical rows and mapped bytes separately. Choose a wave that fits the whole cohort, through the final token, on each compared arm. Without `--execute` the runner prepares the private overlay and plan. Only `complete.json` records a successful measured run.

The independent `ref` launch runs ordinary resident TP8 generation on the untouched SGLang package and original prompts. It compares the first token with the TP4 capture and saves all 512 subsequent token IDs privately. Its receipt carries no timing. A checks its file-restored output against this reference. B/D/E can check against the verified A receipt. Inspect `independent_native_reference_verified` before treating cross-arm equality as evidence of agreement with native generation.

Every timed arm checks the token IDs delivered to the client against the eight rank hashes and requires length termination. D/E also read back the actual resident main K and V at prompt positions 0, 127, 128 and the final row, for every request and resident layer, before the first decode. Each rank records its checked layers and probe count. The import receipt separately covers all host payload layers.

Each SGLang response contains the restored P boundary plus 512 fresh D tokens (`max_new_tokens=513`, greedy, EOS ignored). The worker hashes the 512 D tokens separately and reports the producer token. The HTTP request disables logprobs. The timed interval starts at decode dispatch 33 after 32 warm forwards and spans the requested consecutive full-graph replays (minimum 128). Eight ranks must confirm identical ordered request IDs and outputs, the same raw and graph batch size, native overlap, and all 60 restored layers. A final overlap launch that produces no committed output is outside the timed interval. Two forward-stream CUDA events measure elapsed device time; a monotonic enqueue clock measures the same dispatch boundaries. Per-rank clocks and conservative maximum-rank host and CUDA token/s are retained. Window monitoring uses host-side IDs, counters and graph keys. Rank receipts and output hashing occur after completion. Separate board monitoring samples SM and memory MHz every 250 ms and records UUID-matched min/max over the common TP window. Supply `--expect-sm-mhz 1410` only if that is the experiment's required clock. Compare the observed clocks across arms and repetitions. This runner has CPU integration coverage with the frozen release. The first hardware run still needs to establish its TP8 receipts and clock evidence.

```bash
MINIMAX_RELEASE_INSPECTION="$RELEASE" OMP_NUM_THREADS=1 python -m unittest \
  benchmarks.test_minimax_pd_steady benchmarks.test_minimax_resident benchmarks.test_minimax_overlap
```


Use `--stream` for cross-engine client measurements. Both adapters use the same cumulative **fresh D** token counts and monotonic arrival timestamps. The client reports per-request mean TPOT p50/p95 across requests with observed endpoint counts, single-token interval p50/p95 over observable adjacent updates, and complete wave-frontier p50/p95 when all boundaries are individually visible. A coalesced update is counted once with its real delta. Whole-window throughput is available when both endpoints coincide with observed updates for every request. Private event files retain the counts and timestamps.

For an equal-host-budget series, pass e.g. `--host-budget-gib-per-rank 16` to audit actual allocated host main KV, and run a fresh calibration with `--host-ratio R` on B/D/E to use more or less host memory. The audit checks allocation after execution and rejects a result above budget. It does not cap native allocation or guarantee startup under a tight cgroup. Raise the available memory or choose a lower ratio before launching when necessary. Record the achieved B, per-rank host bytes and remaining budget at each ratio, along with the three host snapshots (before service, after startup, after the wave), which include node-wide MemAvailable and visible cgroup-v2 usage/limits. Compare the same wave, HBM fraction and host budget across arms. Native ratio 2 is a calibration starting point. A single passing wave measures a lower bound on achievable B.


Generate the pair once before viewing validation results. The historical Nov 22 calibration contains three train windows with selected/miss counters by rank and layer. Pool each rank's counts across these windows, then order all layers by their worst rank's miss fraction and layer ID. Both configurations use these identical groups, per-bin miss rates, target SLO, watermarks, dwell, physical budget contract and initial residency. Both disable stale-hit reuse to isolate the routing mode. Fixed-level comparisons pin the same set, for example by replacing `--initial-level 0` with `--fixed-level 2` and using a fresh destination; the first 16 of the same 48 managed layers then start and remain offloaded. Dynamic comparisons leave `--fixed-level` absent. The same policy thresholds can yield different observed transition schedules; use the per-rank level receipts. Supply the same `--host-ratio`, `--host-budget-gib-per-rank` and `--mem-fraction` when generating and running a budgeted pair.

The generator records the historical file digest, selected training fields, complete order and group hash provenance, both config digests and the sealed validation selector digest. The historical aggregate has no issue IDs. Independent source-disjointness requires the private source ledger/exclusion audit. The native holdout results in that historical file and the current validation outputs do not enter the policy.

For the primary cross-dataset generalization run, select the independent Open-SWE validation cohort and add `--open-swe-scan "$OPEN_SWE_SCAN/selected.private.jsonl"` to pair generation. Every requested TP4 RID must match a projected token digest and distinct source tag at the pinned NVIDIA Open-SWE revision. Historical SWE-agent calibration versus the 96 current SWE-agent validation inputs has **unknown issue overlap** unless original source ledgers are cross-checked. Different datasets prove dataset-level separation; issue-level overlap across datasets remains unverified.

## Same-TP8 paired continuation diagnostic

Use the same private COMMON arguments and frozen B8 IDs as the TP4 run. Each command starts and stops one server. Keep the reference directory accessible to all eight workers. Its capture requires 360 KiB per prompt token across eight ranks before filesystem overhead. Configure the private SSD accordingly.

~~~bash
python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm ref --capture-native-tp8 --out "$PRIVATE/tp8paired-ref" --execute
for arm in A B; do
  python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm "$arm" --restore-native-tp8 --reference "$PRIVATE/tp8paired-ref" --out "$PRIVATE/tp8paired-$arm" --execute
done
# Use the exact same frozen D/E policy files, config-pair and resource flags as the original run.
for arm in D E; do
  python -m benchmarks.minimax_pd_steady "${COMMON[@]}" --arm "$arm" --restore-native-tp8 --reference "$PRIVATE/tp8paired-ref" --elastic-config "$PAIR/$arm.json" --out "$PRIVATE/tp8paired-$arm" --execute
done
~~~

The original TP4 manifests select and identify the inputs. The reference runs ordinary native TP8 prompt generation, records the physical rows produced by every actual prefill chunk on each worker, and continues those same live requests for 512 D outputs. It requests the sampled boundary log probability to populate the native handoff metadata. All eight captures preserve distinct rank-local bytes, including potentially different replicas of one mathematical head. The recorder validates the actual worker and every tensor as BF16 and records actual extend counts, prompt offsets and token hashes. The older TP4 producer and the TP8 launcher both request a 2,048-token chunk limit and 128-token pages. Their native extend batches can differ.

A restores the native main K/V and index into device rows. B/D/E restore main K/V into native host rows and index into native device rows. Every import compares every byte of all 60 layers and includes the final partial page. On D/E, the first decode batch additionally checks every prompt row in each currently resident layer against the verified host rows after native resident fill. This runs once before the 32-step warmup ends and before the steady timing window. The proof reports the actual layer list, total prompt rows and compared K/V rows; an empty list represents zero resident layers. A nonzero initial level follows the native resident-fill path. CPU fixtures verify independent rank replicas, ragged chunks, distinct host and device mappings, and a deliberately corrupted interior resident row. GPU convergence and real nonzero-level migration need hardware confirmation. On completion all eight rank receipts and the independent 512-token greedy suffix must match. Exactness failures remain diagnostic even when all restored bytes match.
