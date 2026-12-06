# GLM-5.3 TP4 side-stream prefetch handoff

The first clean shortwave produced identical output tokens across the serial, side-stream, and HMA all-pages-resident arms. The side-stream profile verified Graph4 replay and **88.3% gather overlap**. The single clean run per arm showed no decode speedup.

## Clean shortwave

All arms used the GLM-5.3-W4A8 14-layer checkpoint on four A100 GPUs, with TP4, a configured batch and graph bucket of four, and async scheduling disabled. The receiver imported the same four sealed prefill requests in the same order. Prompts ranged from 5,731 to 8,321 tokens, and each request generated 160 tokens at temperature zero. GPU KV capacity was 805,306,368 bytes per rank, with an 8 GiB host pool and NUMA node 0 affinity. The serial and side-stream arms used the same six offloaded follower layers `[4, 5, 8, 9, 12, 13]` and both had host-only history rows. The HMA all-pages-resident arm had zero host-only rows.

| Arm | Step p50 (ms) | Step p95 (ms) | Decode tokens/s |
| --- | ---: | ---: | ---: |
| Fixed S6, serial | 10.965061 | 12.129112 | 362.8722 |
| Fixed S6, side-stream v2 | 11.005364 | 12.625465 | 355.9653 |
| HMA all pages resident | 10.4082 | 12.1022 | 381.82 |

All 640 generated tokens matched across the three arms. The side-stream arm was 0.040 ms higher at p50 and 0.496 ms higher at p95, with 1.9% lower measured throughput than serial. Its p50 was 0.597 ms, or 5.7%, above the all-pages-resident arm. One run per arm gives no estimate of run-to-run variance. The resident reference has a different placement, so its timing cannot isolate the cost of moving the same rows. [Clean summary](../../results/glm53-tp4-side-prefetch-20261205/clean-summary.json)

The [offline harness](../../benchmarks/vllm_glm_shortwave_decode.py) measures elapsed wall time between vLLM engine-step outputs. It requires all four requests to advance together at every ordinal from the D32 anchor through D128. This yields 96 intervals and 384 measured output tokens. The clean path leaves the per-step GPU synchronization and worker instrumentation disabled. Step p50 and p95 describe client-visible output cadence. Throughput divides 384 by the full elapsed window. The harness verifies the output cohort, while the configured graph bucket needs separate replay evidence.

## Side-stream implementation

The first prototype called native `swap_in` from the resident owner. Its immediate wait joined the gather at the owner and removed the intended overlap with subsequent compute.

The [v2 runtime](../../runtime/vllm_glm_layer_runtime.py) resolves the follower group's residency plan once at the resident owner after Top-K is available. It records a plan-ready event on the compute stream. A single side stream waits for the plan, submits the gathers in follower order, and records a readiness event after each actual follower gather. Each follower waits for its own event at attention consumption and then reads the same resolved physical indices and valid counts. The [overlay](../../runtime/vllm_glm_layer_overlay.py) connects the owner and follower hooks to the pinned vLLM implementation. Stream and event allocation happens during layer registration.

`VLLM_GLM_SIDESTREAM=2` also moves the resolve to the side stream. The plan-ready event is then recorded once the owner's Top-K is available, and the side stream runs the resolve ahead of the gathers. This mode has CPU tests only. [Remaining headroom](glm53-tp4-side-prefetch-headroom-20261205.md) gives the estimate and the A100 acceptance steps.

This reuses Hybrid's native `_resolve_residency` and `_swap_rows`. One owner selection drives the group's plan, and each follower reads its own host KV and writes its own hot buffer. The native path `_resolve_and_stage_group` queues these gathers in order on the compute stream. The side-stream variant preserves the resolver and gather operations and changes their submission and wait placement. Reuse the native plan only across layers with compatible source, resident, and hot layouts.

## Reproduce with the private kit

The repository provides the runtime, timing harness, and profile analysis. The shortwave launcher, pinned receiver environment, 14-layer checkpoint, sealed prefill capsules, and raw run receipts are supplied separately through the private experiment kit.

1. Make a fresh copy of the frozen TP4 shortwave kit for the trial. Keep the launcher, checkpoint, sealed prefill source, and receiver configuration from that kit. Copy the matching repository runtime and benchmark files into the copy at their repository-relative paths. Keep the original kit and trial outputs intact.
2. In the kit's shortwave child, call `run_decode(llm, prompts, params, root)` in place of the timed generation call. Preserve the existing import and placement code, the sampling parameters, and the private comparison of terminal outputs. The helper returns the final outputs in prompt order and writes `shortwave-decode-timing.json` in the run directory.
3. Launch the fixed S6 receiver with `VLLM_GLM_SIDESTREAM=0` for serial and `VLLM_GLM_SIDESTREAM=1` for side-stream. `VLLM_GLM_SIDESTREAM=2` selects the side-stream resolve. Use the kit's HMA all-pages-resident receiver for the resident reference. Give each arm a fresh output directory, use the same sealed inputs and settings listed above, and leave `VLLM_GLM_SHORTWAVE_PROFILE` unset for clean timing. Check the placement receipts and terminal token comparison before accepting the timing.
4. Run a separate profiled twin with the same receiver configuration. Enable `VLLM_GLM_SHORTWAVE_PROFILE=1` and set the `LLM` option `worker_extension_cls="benchmarks.vllm_glm_shortwave_decode.ShortwaveProfileWorker"`. Wrap the receiver with Nsight Systems using `--wait=all --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`. The named worker calls bracket D64–D80. Export the capture to SQLite and use `python -m benchmarks.nsys_glm_side_overlap TRACE.sqlite shortwave-decode-timing.json overlap.json --gathers 6`. Add `--resolves 3` to also check the resolve count and report how much resolve time has no concurrent compute. Use clean runs for throughput and step percentiles.

## Nsight result

The first two attempts failed during profiler setup and worker RPC serialization. Mounting the profiler's installation directory and using the named worker extension fixed both. The successful D64–D80 run matched all 640 clean output tokens. Each rank recorded 17 B4 Graph4 dispatches. CUDA node attribution found six captured compact gathers per rank and step, 408 total. The gather stream overlapped non-collective compute for 88.3% of the total gather duration across all 68 rank-step pairs. At each step's longest GPU-span rank, the medians were 67.9 µs gather time, 59.5 µs overlapping time, and 7.8 µs without concurrent attributed kernels. These are GPU interval measurements. Clean TPOT remains the measure of elapsed decode time. [Rank-step overlap data](../../results/glm53-tp4-side-prefetch-20261205/profile-overlap.json)

The remaining 7.8 µs of non-overlapping gather is small compared with the 597 µs clean p50 gap to resident. For this B4 point, compare matched serial, side, and resident timelines for resolve, event waits and decode gaps before tuning gather queue depth. For launch or bandwidth optimization, use a workload with higher measured miss traffic. Keep identical placement and output checks between fixed-S6 arms, and keep per-step swap counts and the raw Nsight capture in the private kit.
