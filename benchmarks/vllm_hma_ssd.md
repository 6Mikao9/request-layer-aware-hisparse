# MiniMax r29 file handoff status

The native-pressure r29 baseline runs prefill and decode in the same service. Its CUDA graph and HMA allocation receipts describe that service. A sequential SSD-backed P/D run needs a producer-exit receipt, a fresh decoder allocation, import receipts and sustained decode evidence.

The r29 HiSparse NIXL adapter transfers stable host pages and per-group device regions from a peer. The scheduler returns a live engine ID, host, port and temporary lease for remote blocks. Those identifiers expire when the producer exits. The simple disk offload backend unlinks and truncates its file at initialization and unlinks it at close.

The CPU-tested module vllm_hma_ssd.py serializes canonical logical rows to actual binary files and restores them into different fresh row locations. Its rank receipts bind all 60 layer main/index regions, fixed TP8, input identity, revision/layout hashes and first token. The r29 scheduler page planner permits an allocated resident partial tail and verified completed host pages. The Torch view preserves padded host-block strides. A rank-local receipt or passing this module's unit tests does not indicate native decode took place.

The first B1 service adapter below binds native resident allocations. Long requests with spilled history require a scheduler handoff of validity and physical page maps and a completed shared-writer mirror event. Service and GPU numerical qualification remain pending.

CPU regression: python -m unittest benchmarks.test_vllm_hma_ssd

## Resident-source P export

Use the confirmed r29 V2 native service argv JSON inside the original container. Mount this checkout read-only, the exact checkpoint and tokenizer, and a private writable SSD parent. Preserve r29 HMA settings and breakable graph environment. Use a short, real text prompt as an integer JSON array in input-ids.json for this first test. The checkpoint digest identifies the actual weights manifest supplied by the operator.

```sh
python -m benchmarks.vllm_hma_producer --model /model --argv /private/r29-argv.json \
  --input-ids /private/input-ids.json --out /ssd/new-capture \
  --checkpoint-sha256 "$WEIGHTS_MANIFEST_SHA256" --execute
```

In a second terminal send those exact IDs to /v1/completions with greedy sampling and max_tokens=2. Capture occurs at the first real decode step, after native prefill and sampling. If EOS ends generation before that step, no capture is published. Check complete.json plus all eight rank receipts before stopping P. The hook uses native V2 block tables, resident-layer tensors and one-head index buffers. It rejects spilled or null pages in this first profile. A short diagnostic run can still miss a resident allocation; that is a failed export. The separate resident/host planner has not yet been integrated for spilled long requests. The hook is available for hardware validation; no claim of successful GPU capture or fresh D decode follows from CPU validation.

## B1 receiver and independent suffix check

The native r29 consumer path is available for qualification with a single resident-source request. It has not been exercised in a GPU service here. Each arm uses its own TP8 process. The decoder advertises the exact saved prefix through the native KVConnector scheduler API and schedules one real boundary token. Its worker restores fresh resident and index locations and fills the HMA host region. Shared host blocks use the TP0 writer with an all-rank readback. A missing resident page, unexpected host layout, missing receipt, local prefix-cache hit or suffix mismatch fails qualification. Spilled long inputs and concurrent admission require further work.

While the producer launched above is running, collect the reference with the actual native first-token and suffix IDs:

```bash
python -m benchmarks.vllm_hma_decoder capture-request --capture /ssd/new-capture \
  --input-ids /private/input-ids.json --model "$SERVED_NAME" --url http://127.0.0.1:8000 \
  --tokens 8 --out /ssd/new-capture/reference.json
```

Stop P and its workers. Verify the eight allocated GPUs are free before starting D with the same native r29 base argv, physical layout and immutable checkpoint. Mount the completed capture read-only. Use a new private writable directory for the receive job.

```bash
python -m benchmarks.vllm_hma_decoder launch --capture /ssd/new-capture --model /model \
  --checkpoint-sha256 "$WEIGHTS_MANIFEST_SHA256" --argv /private/r29-argv.json \
  --out /results/ssd-decoder --execute
python -m benchmarks.vllm_hma_decoder decode-request --capture /ssd/new-capture \
  --input-ids /private/input-ids.json --model "$SERVED_NAME" --url http://127.0.0.1:8000 \
  --reference /ssd/new-capture/reference.json --tokens 8 --out /results/ssd-decoder/compare.json
```

Only compare.json together with the eight loaded-rank receipts qualifies continuation. Reference and output token IDs are private experimental data.


## One-command lifecycle

In an exclusive Linux container exposing exactly eight GPUs, use the immutable weights manifest for the mounted model. The runner hashes this actual file. It checks local loopback readiness, uses a new private directory, terminates its own process group after each stage, and waits for all eight GPUs to become idle before advancing. Use an argv whose bound port matches --url. Fresh allocation checks stop if another compute client is present.

```bash
python -m benchmarks.vllm_hma_preflight /workspace/vllm-src/vllm
python -m benchmarks.vllm_hma_roundtrip --argv /private/r29-argv.json --model /model \
  --weights-manifest /private/checkpoint-manifest.json --input-ids /private/input-ids.json \
  --out /ssd/new-roundtrip --served-model "$SERVED_NAME" --url http://127.0.0.1:8000 --tokens 8
```

CPU preflight checks the native method signatures and scheduling source, and exercises the custom connector's boundary accounting for 127, 128 and 129 tokens. It does not perform native allocation. P uses the original eight-token budget; D receives the original prompt plus the sampled boundary and a seven-token budget. Natural EOS can end either sequence earlier. Comparison requires the exact native suffix. The outer complete.json requires both processes to have exited, both GPU allocation checks and the inner qualification receipts.

## Host-backed TP8 decode wave

The wave receiver consumes multiple independent, completed **vLLM** capture directories. Each directory must have all eight native rank payloads, the boundary receipt and a greedy reference made with a common output budget. A large SGLang archive cannot be supplied to this interface. Supply a private JSON array, one object per request, with absolute paths in the fields capture, input_ids and reference. input_ids names the saved integer-array file, reference the corresponding P reference.json. Start with two non-page-aligned requests; use larger actual cohorts after this qualification succeeds.

```bash
python -m benchmarks.vllm_hma_wave launch --cohort /private/cohort.json --out /results/wave \
  --argv /private/r29-argv.json --model /model --weights-manifest /private/checkpoint-manifest.json --execute
python -m benchmarks.vllm_hma_wave run --cohort /private/cohort.json --out /results/wave \
  --served-model "$SERVED_NAME" --url http://127.0.0.1:8000
```

The launch hook checks the exact r29 scheduler source SHA and extends its NIXL-only host-import capability check for this connector in process memory. The installed checkout stays read-only. The scheduler reserves per-request logical host, index and tail mappings, parks the requests as waiting for remote KV, and accepts native finished_recving only after every request's two-phase TP8 write/readback vote. The last resident page is restored for both aligned and partial prefixes. Null non-tail resident pages are represented by canonical host history. A shared host region has one writer; all ranks verify it. Errors propagate through failed_recving with native failure policy fail. Worker I/O during the pre-decode transfer is synchronous to the worker, while admission is asynchronous to the scheduler. The cohort must fit all requested allocations simultaneously.

New waves default to `--import-placement auto`. The native scheduler first tries resident allocation and may choose host-backed fallback under pressure with HiSparse enabled. The result records the selected allocation paths, actual imported host-only rows and whether native HiSparse was enabled. Use `--import-placement host-diagnostic` to reproduce forced host placement. Old receipts without a policy marker are recorded as legacy evidence.

The default receiver releases the cohort after all ranks finish readback. During default auto import the benchmark rejects native main-pool reclaim to protect unverified resident destinations. A wave that needs reclaim during intake lies outside this default receiver's capacity evidence.

For TP4 MiniMax clean/profiled capacity diagnostics, opt in with
`--staged-admission` and keep `--import-placement auto`. Each request's
four-rank readback publishes its native completion. Verified pages can
participate in native reclamation while the rest of the cohort imports.
Decode starts on a new scheduler iteration after all requests publish and
pending native transfers settle. Reports separate initial placement paths
from completed evictions and observed prompt placement. A stalled admission
is recorded as a stalled run. This does not establish the engine's native
capacity limit. Use the same admission setting in each clean/profiled twin.
For a batch-size sweep, `--fixed-context-length` pins the launch context
across all B values. It must cover the longest prompt, the imported
boundary token, and the full decode budget.

Placement snapshots are scheduler-native planned and confirmed page maps.
Initial imports have four-rank readbacks. The snapshots do not measure
individual GPU rank misses. The terminal record counts 512 scheduled
decode ordinals and reports pending work both at the last schedule and
after native output handling. Initial placement is written before decode.
Later records remain buffered until the cohort finishes or the run fails.

Optional `--export-source-layout` on native TP4 MiniMax launch writes
`source-layout.json` after hybrid cache registration. It verifies the
original producer layout SHA and exports metadata only. See the
[ordinary GPU-cache receiver](vllm_minimax_resident_pd.md) for reuse.

The client checks all actual native suffix IDs, one sampled boundary per original request, eight rank receipts per request, and at least one native full graph return with the actual whole cohort at the requested bucket. It rejects prompt recomputation and partial rank traces. The graph log is qualification instrumentation. Its overhead is not an uninstrumented performance result. Host-backed and multi-request code is CPU-qualified only unless a real complete.json is available. The simultaneous barrier can wait if the wave exceeds native allocation or if the HTTP service delivers only a subset of requests; the client times out and no successful receipt is emitted.

## Generate all vLLM captures with one native prefill service

The r29 TP8 producer loads the checkpoint once and admits one request at a time. Supply a private JSONL with an input_ids array per real text request. Each request uses the same greedy budget and natural EOS. A rank records native prefill-boundary bytes once per input digest; a private reference records the first output token and the independent continuation. The capture client publishes cohort.json only after it checks all eight rank identities and 120 main/index regions per request. The current GPU hook requires resident P history, so spilled long requests fail explicitly. This command is for a separately allocated TP8 window.

```bash
python -m benchmarks.vllm_hma_batch_producer launch --workload /sealed/requests.jsonl \
  --model /model --weights-manifest /private/checkpoint-manifest.json --argv /private/r29-argv.json \
  --tokens 128 --out /ssd/vllm-wave-p --execute
python -m benchmarks.vllm_hma_batch_producer capture --out /ssd/vllm-wave-p \
  --url http://127.0.0.1:8000 --served-model "$SERVED_NAME" --tokens 128
```

Stop P and verify its eight GPUs are idle. Use /ssd/vllm-wave-p/cohort.json as the --cohort argument to both vllm_hma_wave commands above. Input IDs, references and caches stay private.

For a four-KV-head configuration, r29's MiniMax model shards or repeats the main KV head according to TP. The corresponding QKV weight loader maps a TP8 rank to source TP4 rank floor(rank/2). The index query projection follows KV head sharding, whereas the persisted index key uses a single replicated head. Native TP4/TP8 numerical equality, rankwise index-key equality, checkpoint-specific block layout, boundary equality and continuation equality need independent evidence before converting any snapshot. No TP4-to-TP8 repack is enabled.

### Clean and profiled steady decode windows for MiniMax and GLM-5.1

Run batch producer launch and capture with `--output-policy fixed-512` on the complete sealed input list. Both P and D send `ignore_eos=true, max_tokens=512`. The P boundary token is recorded separately. P also generates the full 512-token independent greedy continuation from the boundary-extended prompt so D's final token is checked. There is no length-based input selection. Launch two fresh D instances in sequence for each B with the same argv, cohort, model, manifest and alias; the first B sealed inputs retain original order. Warm 32 real D outputs and measure the following 480 intervals. Set MODE to clean or profiled and use distinct fresh D directories.

```sh
python -m benchmarks.vllm_hma_wave launch --mode "$MODE" --batch "$B" --output-policy fixed-512 --warm-tokens 32 --intervals 480 --cohort "$P/cohort.json" --out "$D" --argv "$ARGV" --model "$MODEL" --weights-manifest "$MANIFEST" --execute
python -m benchmarks.vllm_hma_wave run --mode "$MODE" --batch "$B" --output-policy fixed-512 --warm-tokens 32 --intervals 480 --cohort "$P/cohort.json" --out "$D" --url "$D_URL" --served-model "$ALIAS"
python -m benchmarks.vllm_hma_wave_timing clean-B/complete.json profiled-B/complete.json
```

The operational connector waits for TP8 import and readback before native admission. Clean mode uses an initialization hook to bind the connector. It adds no per-step worker logging or replay hook. After the first warm output tokens, the client times the monotonic arrival of successive wave frontiers (the last member to receive the same token ordinal). It counts validated native token IDs. The shared client cadence analysis records coalesced updates. Hidden token boundaries suppress complete-frontier percentiles; whole-window throughput remains available when both endpoints are observed for every request. The window excludes admission, SSD import and initial warm tokens, and reports client-observed decode cadence including transport. It cannot isolate device-only latency. Raw per-request IDs and receive times remain in the private receipt.

The profiled twin confirms all eight ranks reached the same requests, with one scheduled decode token per request, from the imported prefix and over every measured ordinal, returning from the full graph at the exact chosen B. A padded bucket, partial batch, mixed prefill, insufficient steps or mismatched suffix fails. Compare only the paired clean result; the profiled arm can be wrapped in Nsight for separate GPU measurements. The actual batch and graph evidence belong to the twin, while clean mode obtains all-rank import evidence directly. V4 requires its own complete compression-state handoff before entering this protocol.

For natural stopping, use `--output-policy natural --tokens N` on P and `--mode natural --output-policy natural` on D. P and D use the same budget and EOS policy. Every original prompt remains in cohort.json. If P naturally ends at the boundary, its raw input, output IDs and stop reason remain in the denominator and it needs zero D steps. For continuing requests record and validate the native D finish reason and entire suffix. Natural stopping metrics are distinct from the fixed-work throughput window.

D writes runtime-0.json through runtime-7.json after native cache initialization. These receipts report the resolved SchedulerConfig.async_scheduling, VllmConfig.max_concurrent_batches, VllmConfig.num_lookahead_tokens and graph mode. The paired result requires rank agreement and equal settings across the twins. The concurrency ceiling and speculative lookahead are configuration values; neither establishes an observed CPU-to-GPU scheduling lead. Profiled host-forward timestamps are monotonic execute_model entry/return times, which may precede asynchronous GPU completion. Use a correlated Nsight timeline to measure actual lead.
