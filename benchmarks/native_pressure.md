# Paired natural-EOS TP8 pressure run

The common client uses the engines' native OpenAI completions support with a batch of pretokenized prompts. Each engine performs its own real prefill. The pinned SGLang ModelRunner.forward and the inspected vLLM V1 GPUModelRunner.execute_model expose incompatible KV representations; the client shares only token IDs and sampling parameters. Use identical checkpoint, tokenizer, TP8, served model alias, attention policy and GPU memory budget. Disable speculative decoding, prefix reuse across runs, data and pipeline parallelism and unrelated traffic. Run on the same Linux node and time namespace as the worker processes, using fresh services and output directories. Bind GPUs exclusively to each arm in turn.

Set these variables **before** starting each unmodified service command. Choose a dedicated empty trace directory for each service. The probe uses Python's sitecustomize and must be the active startup module in each worker. For images with their own mandatory sitecustomize, import the probe's initializer from that existing startup module. Preserve its existing setup. Check for eight rank files after a warm-up request. Use the vLLM V1 GPUModelRunner fork and CUDA graph configuration of the chosen model. The probe counts actual PyTorch graph replay returns during the model forward; this count alone does not distinguish full versus piecewise graphs. Disable piecewise graphs for a full-graph comparison.

```bash
export HISPARSE_PRESSURE_ENGINE=sglang  # use vllm for the second service
export HISPARSE_PRESSURE_TRACE=/private/sglang-pressure
mkdir -m 700 "$HISPARSE_PRESSURE_TRACE"
export PYTHONPATH="$PWD/benchmarks/pressure_probe:${PYTHONPATH:-}"
```

After starting and warming each service, read its **resolved** capacity, using SGLang server_info and allocator diagnostics or vLLM startup KV block counts and resolved scheduler configuration. Supply both readings as a JSON array in limits.json. Each object has integer fields max_running_requests, logical_token_slots, page_size and context_length. For the elastic arm use the allocator's actual logical backing and active-request cap. For the hybrid vLLM fork use the actual logical backing allocator rows, independently from physical GPU KV, hot storage and host bytes. Keep physical free memory, graph sizes and engine configuration as separate run evidence. The planner greedily admits the same ordered real JSONL input_ids within both paged token budgets including maximum generation. A shared capacity reading can overpredict actual concurrency. Verify the attained batch in the result.

```bash
python -m benchmarks.native_pressure send --workload /private/sealed/requests.jsonl \
  --limits /private/limits.json --out "$HISPARSE_PRESSURE_TRACE" \
  --url http://127.0.0.1:8000 --model same-model --max-tokens 1024
python -m benchmarks.native_pressure compare /private/sglang-pressure /private/vllm-pressure --intervals 128
```

Run send once per service. Keep EOS enabled. The comparison checks identical request bytes including the output budget, actual batch and graph returns on every rank, and a common number of contiguous pure-decode intervals. A vLLM step with fresh requests, a resume, uncomputed prompt tokens or multi-token work is excluded. SGLang mixed/extend dispatches are excluded. Early EOS can shorten the window below the predeclared requirement; report that outcome. The throughput uses host forward-to-forward cadence including scheduling gaps; observer overhead applies to both arms. The current implementation records graph calls and batch sizes, not per-token GPU kernel durations, per-request SLOs or full-graph bucket identity.

The historical B32 fixed-work runner forces ignore_eos for 512 outputs. The B48 swap/reallocation replay driver executes CPU traces. Neither supplies a natural-EOS cross-engine service result.

## Launch, read capacity, and repeat without the observer

Inside each TP8 container use the native service argv JSON from the verified engine build. For the MiniMax vLLM r29 fork keep the HMA backend, 16 GiB host/hot configuration, top_k_groups=16 and hot=4096. Supply the command that actually launched that build, including its registration entry point. A stock vLLM executable cannot reproduce an unregistered fork backend. The launcher replaces inherited B1 capture sizes with powers of two below the requested batch and the exact target. It sets vLLM FULL_DECODE_ONLY or SGLang full decode with prefill graphs disabled. Inspect launch.json for selected graph sizes and workload/argv digests. Preserve prefill chunking settings and use the checkpoint's supported context. The launcher sets maximum context from the longest real input plus the requested output budget. It does not set an aggregate 32K-token KV ceiling.

```bash
python -m benchmarks.pressure_service --engine vllm --argv /private/r29-service-argv.json \
  --workload /sealed/requests.jsonl --max-tokens 1024 --model-alias same-model \
  --out /private/vllm-diag --diagnostic --execute > /private/vllm-diag.log 2>&1
python -m benchmarks.pressure_capacity --launch /private/vllm-diag/launch.json \
  --url http://127.0.0.1:8000 --rank-capacities /private/hma-logical-rows.json --page-size "$VLLM_BLOCK_SIZE" > /private/v-limit.json
```

Use --engine sglang with the PR runtime.launch native graph service argv. For SGLang read /server_info and pass --logical-rows from the live HiSparse logical allocator if the endpoint only exposes physical GPU rows. Supply its actual --page-size. For vLLM the active-request upper bound comes from the launched setting and the context from /v1/models. Supply a measured HMA allocator snapshot with role "logical_backing" and ranks containing eight objects with rank and logical_token_slots. The reader uses the smallest rank value and rejects missing evidence. GPU KV cache size, host GiB and hot GiB do not establish this number. The launcher drops inherited --max-total-tokens. SGLang can retain a measured physical cap via --measured-max-total-tokens and --capacity-evidence, whose digest is recorded. Preserve logs as evidence. Combine both readings using `jq -s . /private/s-limit.json /private/v-limit.json > /private/limits.json` and run the common send/compare sequence above. Diagnostic throughput includes in-process per-step tracing.

Restart each service with the identical argv, workload, budget and new --out directory, omitting --diagnostic. Use send with the same limits. The clean receipt carries aggregate completion usage and client-observed end-to-end tokens/s, and token-weighted visible-text TPOT when both arms return usage. The latter divides the sum of first-to-last visible-text times by the number of post-first generated tokens; stream buffering can move either boundary. It is not an inter-token latency distribution. Diff payload_sha256 before comparing. The clean service has no per-forward trace, so its client metrics cannot independently certify a pure-decode window; report its diagnostic sibling's actual batch and replay evidence separately.

```bash
python -m benchmarks.native_pressure compare-clean /private/sglang-clean /private/vllm-clean
```


For r29 retain VLLM_USE_V2_MODEL_RUNNER=1, VLLM_USE_BREAKABLE_CUDAGRAPH=1 and /workspace/vllm-src on PYTHONPATH when enabling the diagnostic. V2 dispatches through vllm.v1.worker.gpu.model_runner.GPUModelRunner.execute_model. The observer excludes dummy and profile calls, checks cached-request progress against req_states.prefill_len.np, and records separate returned full dispatches, actual PyTorch replay segments, breakable dispatches and captured token bucket. A breakable piecewise replay without a returned ModelCudaGraphManager.run_fullgraph has zero qualifying full dispatches. V1 retains its own execute_model adapter. Without the V2 switch the V1 probe alone cannot certify r29.

### Saturated open-loop service comparison

Start each clean engine with its own measured feasible concurrency under identical model, quantization, GPU/host resource allocation and graph policy. Preserve the two capacity and launch receipts. Use the same tokenized long-agent JSONL, seed-free greedy sampling, budget, client worker count, and rate for both runs. Use enough HTTP workers to exceed the larger observed engine batch; the executor queues pending arrivals independently of completions. The configured server limit is not a measurement of actual batch. Validate achieved concurrency separately with the diagnostic replay.

```sh
python -m benchmarks.saturated_service run --workload agent.jsonl --launch sglang/launch.json --out sg-clean.json --url http://localhost:30000 --model shared-model --gpu-budget 8x80GiB --host-budget 512GiB --rate 10 --workers 256 --warmup 8 --max-tokens 512 --ttft-slo 4 --tpot-slo 0.08
# Repeat with vLLM launch, URL and output path, keeping the offer and budgets identical.
python -m benchmarks.saturated_service compare sg-clean.json vllm-clean.json
```

The first warmup rows finish before the measured origin. Row i of the remaining manifest arrives at i/rate seconds. TTFT includes client backlog and ends on first visible text; request TPOT is the observed time from first visible text to stream completion divided by server usage completion_tokens minus one. Completion trailers and text buffering can affect this client metric. Missing timing stays null. Output token/s counts stop and length responses over the first scheduled arrival through final drain. Goodput counts stop responses satisfying both latency targets per second; one-token responses have no measurable TPOT and are excluded from goodput. With no custom stop strings the API stop reason is the natural-stop proxy. Failed, length and stop counts retain the full offered denominator. The report preserves every request and the clean launch command. Budget labels are operator declarations; verify actual allocations independently. Run Nsight and graph probes in separate processes from these clean runs.

### MiniMax TP8 with a 16 GiB per-rank host KV budget

For the measured 60-layer BF16 layout (30,720 host bytes per token per rank), page size 128, and `host_to_device_ratio=1`, the pinned host pool sizes to `(P // 128 + 1) * 128` rows. The extra page explains the stock measurement of 189,568 rows for P=47,360 at ratio 4. Use identical SGLang flags for stock and elastic, including ratio 1, the same static memory fraction, B64 request limit and graph sizes. Set the ratio inside each native argv's existing `--hisparse-config`. Verify the running pool sizes from each arm.

The following derives the pressure launcher's cap and evidence file from the host budget. Run it in the private experiment directory and pass the resulting options to each existing `benchmarks.pressure_service` invocation.

```bash
CAP=$(python - <<'PY'
import json
from pathlib import Path
budget, row, page, ratio = 16 * 2**30, 30720, 128, 1
cap = ((budget // row // page - 1) // ratio) * page
with Path("host-budget.json").open("x") as file:
    json.dump(dict(host_bytes_per_rank=budget, row_bytes=row, page_size=page,
                   host_to_device_ratio=ratio, max_physical_rows=cap), file)
print(cap)
PY
)
CAP_ARGS=(--measured-max-total-tokens "$CAP" --capacity-evidence host-budget.json)
# Append "${CAP_ARGS[@]}" to each SGLang pressure_service invocation.
```

This yields 559,104 physical rows before any lower HBM constraint. Pinned `kv_cache_configurator.py::_apply_token_constraints` takes the minimum of automatically profiled capacity and the user limit. The effective ratio-1 limit is therefore `min(auto_P, 559104)` after page alignment. The 16 GiB limit covers host KV payload and reserves no bytes for other process allocations. Across TP8 it permits just under 128 GiB of host KV. A common ceiling does not guarantee equal actual pool use or B64 residency; record actual admission and residency separately for each implementation.
