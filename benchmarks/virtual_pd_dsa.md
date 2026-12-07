# GLM-5.1 sequential file P/D on the same TP topology

For the six-role TP8 A100 wave and the SM80 numerical gate, use the [GLM-5.1 SM80 runbook](glm51_sglang_sm80.md).

Use the pinned SGLang interpreter (`e7399a46f420d5903c3f2eddee74f0f9cfe68e11`) and a fresh shared directory on a filesystem supporting hard links. Both servers must use the same checkpoint, tokenizer, model revision and TP size. Run the following commands from this repository. Set `MODEL_PATH` to the deployed checkpoint and `MODEL_REVISION` to its immutable revision. Set `HISPARSE_CONFIG` on both shells, for example `export HISPARSE_CONFIG='{"top_k":2048,"device_buffer_size":4096,"host_to_device_ratio":4}'`. Before GPU allocation, point `SGLANG_PACKAGE` to the pinned source directory containing `srt/` and run the CPU checks:

```bash
python -m benchmarks.virtual_pd_dsa_server --role prefill --preflight-source "$SGLANG_PACKAGE" --root /ssd/glm-wave1 --revision "$MODEL_REVISION" -- --tp-size 8
python -m benchmarks.virtual_pd_dsa_server --role decode --preflight-source "$SGLANG_PACKAGE" --hisparse-elastic-config runtime/fixtures/elastic/glm51_quant_steady.json --root /ssd/glm-wave1 --revision "$MODEL_REVISION" -- --tp-size 8 --hisparse-config "$HISPARSE_CONFIG"
python -m unittest runtime.test_virtual_pd_dsa
```

Start the producer on the eight allocated devices:

```bash
python -m benchmarks.virtual_pd_dsa_server --role prefill --root /ssd/glm-wave1 --revision "$MODEL_REVISION" -- \
  --model-path "$MODEL_PATH" --tp-size 8 --port 30000
```

Send a text request to `POST /generate` with an explicit unique `rid`, prompt IDs, fake bootstrap host and bootstrap room. For example:

```json
{"rid":"glm-case-01","input_ids":[1820,9707,13],"bootstrap_host":"2.2.2.2","bootstrap_room":1,"sampling_params":{"temperature":0,"max_new_tokens":4}}
```

Wait for the prefill request to finish and the per-request JSON manifest to appear. Stop the prefill server before reusing its GPUs. Start the receiver and send the same request JSON:

```bash
python -m benchmarks.virtual_pd_dsa_server --role decode --hisparse-elastic-config runtime/fixtures/elastic/glm51_quant_steady.json --root /ssd/glm-wave1 --revision "$MODEL_REVISION" -- \
  --model-path "$MODEL_PATH" --tp-size 8 --port 30000 --hisparse-config "$HISPARSE_CONFIG"
```

The launcher checks the scheduler module hash, installs in-memory hooks in each spawned worker, and delegates elastic decode to runtime.launch with its normal source digest checks. The final prefill send exports resident MLA history, index keys and scales, optional compression rings and basic text metadata. Each shard is written once. Rank 0 publishes the manifest after all TP ranks agree on the checkpoint, request ID, prompt digest and first output token. A new capture of the same request ID needs a fresh run directory.

The receiver uses native fake-PD bootstrap to allocate host and logical slots. At the native transfer commit callback, each rank verifies its file digest, validates the recorded identity and layout, restores its shard, and places the recorded first token and cache counts in native metadata. All ranks must agree before the native callback can admit the request. Worker exceptions stop a failed wave. Restart with clean workers after a failure. Synthetic health checks retain their stock behavior.

The supported path uses text prompts, sampling without returned logprobs or masks, no speculative decoding, native KV checksum disabled, DP/PP/DCP=1, CUDA unshuffled DSA index pages, matching TP, disabled radix caching and a layer-first HiSparse host receiver. The revision is the caller's checkpoint identity. Run `python -m unittest runtime.test_virtual_pd_dsa` for CPU row relocation, two-rank callback simulation, and first-token/request mismatch coverage. GPU model execution and end-to-end numerical equivalence remain unverified.

## Preparing private agent requests

Use an access-controlled directory outside the checkout. Supply UTF-8 JSONL with a stable `source_id` identifying the original conversation or trace and an explicit `split` of `train` or `holdout`. Assign each original conversation to one split before exporting examples. Each record has either the original `messages` array (and optional original `tools` definitions) or a complete `rendered_prompt` with its original generation boundary. The latter is encoded without adding special tokens. The input provider is responsible for trace authenticity and checkpoint identity.

```bash
python -m benchmarks.prepare_dsa_requests --input "$PRIVATE/traces.jsonl" --out "$PRIVATE/glm-pack" \
  --checkpoint "$MODEL_PATH" --revision "$MODEL_REVISION" --bucket-ends 8192 16384 32768 --per-bucket 2
```

The sampler applies the local checkpoint chat template on CPU and selects whole examples by prompt token count. Bucket ends are inclusive. Each split and bucket needs the requested number of distinct sources. A source or token-identical input shared across splits fails validation. No padding, truncation or concatenation is applied. Inspect `manifest.json` inside the private bundle for body paths, digests, source IDs and lengths. Keep holdout requests for evaluation.

Send the **same file** to each sequential server. For example, select one holdout body once, keep its path for the decode phase, and run this command once per phase:

```bash
BODY=$(jq -r '.requests[] | select(.split=="holdout") | .file' "$PRIVATE/glm-pack/manifest.json" | head -n 1)
curl --fail-with-body -H 'Content-Type: application/json' --data-binary "@$PRIVATE/glm-pack/$BODY" http://127.0.0.1:30000/generate
```

Each body fixes the prompt IDs, request ID, room and sampling parameters. The decode worker recovers the first token from the matching producer shard.

## GLM-5.1 and DeepSeek-V4-Flash comparison readiness

For SGLang GLM-5.1 the same producer files can now feed the ordinary resident decoder using `--role decode --resident-decode`. Omit the HiSparse config for that baseline. The ordinary D receives MLA rows in its native device allocation, plus index keys, scales and partial pooling rings. Native HiSparse and PR D use the same capsule but populate native host history and device index state. All arms must start fresh after P exits. Gate on the same first boundary token, full greedy suffix against a matching numerical control, full decode graph replay and observed overlap. The wave launcher explicitly enables overlap and requires evidence of native overlap and graph replay on every rank. Native GLM D and resident D numerical equivalence under TP8 remain unverified.

SGLang DeepSeek-V4-Flash has a different storage contract. The native pool exposes SWA history (or a unified SWA ring), completed C4 and C128 records, index payload and scales, attention and index compressor rings, and request-scoped C128 state. FP8 split-pool layouts also have a separate RoPE region. Inspect the actual stage ratios and layout, and use the pinned allocator and native transfer APIs to obtain fresh D destinations. C4 HiSparse needs host history/admission in addition to logical page tables. `runtime.virtual_pd_dsv4_state` provides CPU-tested capture/restore of the request-scoped component using `request_state_transfer_indices` and `get_request_state_buf_infos`. It is a component only; full file-P/D for V4 still requires SWA, history, index/ring relocation and native pre-admission publication. Existing TP4 native C4 traces do not qualify a TP8 P/D Graph arm.

On the vLLM side the included GLM SM80 attention reference targets a separate hybrid fork. Its ABI probes do not establish the target GLM-5.1 quantization loader, indexer or graph capture. A GLM adapter must export resident/spilled MLA pages, exact index keys and scales, applicable pooling/selection state, then allocate native HMA blocks on D and restore before the first scheduled boundary token. MiniMax's 60-layer K/V-plus-index widths and schema do not apply. For V4 no matching A100 TP8 HMA file producer/consumer was verified. It needs the actual vLLM model's compression-group registration and page mappings, SWA, index and partial compressor state, plus a verified SM80 capture of the real imported decode. Neither engine can infer these layouts from the other engine's file. Validate virtual P/D separately within each engine with matching weights, tokenizer, sampling and TP topology. Compare decode only after the numerical/graph/overlap gates; record import and prefill times separately.

### r29 SM80 numerical consumer qualification

The actual A100 r29 fork registers both GlmMoeDsaForCausalLM and DeepseekV4ForCausalLM. Its paged FP8 indexer has SM80 Triton decode and prefill dispatch. The V4 compressor already uses HMA write/mirror hooks; its C4 and C128 decode branches obtain physical rows through swap_in and physical_kv_cache. These findings supersede extrapolation from the older GLM companion fork. Their presence in code does not establish a model-specific virtual P/D run.

Prepare the two consumer modules against file hashes from the actual r29 image. The output directory must be new. In a disposable image bind the generated files over the corresponding files under the vllm package and put this repository on PYTHONPATH for every worker. Leave shared weights unchanged. For GLM select FLASHMLA_SPARSE, BF16 main KV and PP1/DCP1 with the deployed GLM-5.1 quantized loader. For V4 select the fp8_ds_mla FlashMLA backend. Keep the r29 indexer, compressor, scheduler and HMA dispatch. The default candidate uses the vendored split-KV Triton consumer for GLM BF16 MLA and the existing r29 SM80 row gather/matmul implementation for V4, correcting the separate validity masks. The separately generated --oracle overlay is for numerical comparison only. Neither has a measured full-model speedup.

```sh
python -m benchmarks.vllm_sm80_sparse_reference --vllm-root /opt/vllm/vllm --output-root /tmp/r29-sm80-numerical
python -m benchmarks.vllm_sm80_sparse_reference --verify-loaded /tmp/r29-sm80-numerical/manifest.json
python -m benchmarks.vllm_sm80_sparse_gate --device cpu
python -m benchmarks.vllm_sm80_sparse_gate --device cuda --installed-manifest /tmp/r29-sm80-numerical/manifest.json
```

The GLM gate uses already-resolved physical MLA rows and masks invalid holes. V4 reads packed 576-byte data rows and separate per-page UE8M0 scale planes; each attention candidate set has its own valid length. In original r29 the SM80 path concatenates full-width SWA and compressed rows, then masks only a single combined prefix. When SWA has padding before valid compressed rows this can attend to stale padding and omit real compressed rows. The oracle gathers only addressed bytes. The default candidate retains the original gather and BF16 probability rounding. The CUDA gate changes physical indices and replays a captured operator graph. Subsequent full-model qualification still needs the target weight loader, ready prefill/import, fresh D with correct partial state, real output suffix and clean full-graph TP8 replay.

The r29 native FlashMLA interface specifies a leftmost prefix for `topk_length` (flash_mla_interface.py, lines 95 and 206). The HMA CUDA resolver instead counts valid slots, stores each selected row at its original column, and writes -1 for invalid entries (hisparse_kernels.cu, lines 381–400). At the HMA boundary the candidate preserves selected order and holes and ignores positive entries after the declared number of valid IDs. At ordinary native prefix boundaries it masks every column past the declared extent. For V4 the masks apply before dereferencing either page set. The CPU integration regression extracts the generated r29 decode method and exercises C4 and C128 against a simulated HMA resolver with both internal holes and out-of-range trailing padding. Set VLLM_R29_SOURCE to the unpacked vllm package to enable it.

### GLM-5.1 r29 TP8 native file P/D qualification

With the cyankiwi GLM-5.1 4-bit checkpoint at revision 4665456d640bdad1661ac3123c976ca71db7c800, the target has 78 MLA layers and 78 independently registered index caches. Each rank exports 156 regions. Each MLA row is 1152 bytes of BF16 latent plus RoPE. The native indexer stores 128 E4M3 key bytes followed by four FP32-scale bytes per token. The writer/reader preserve those bytes and physical page strides. The mapping also follows r29's checkpoint-configured skip pattern if present. The weight index contains 81 shards, compressed-tensors group-32 W4 experts across 19,200 routed expert instances, with unquantized split indexer/MLA inputs to the r29 fused projections. Use target-only decode; this checkpoint exposes no layer-78 draft weights in its index.

Run the model-specific preflight in the r29 container; use --metadata-only only on a workstation without the actual weight shards. The full check verifies presence of every indexed shard and names of all main/index projection components and routed-expert tensors. It does not load or dequantize the weights. Keep explicit backend selection and quantization identical on P and D. With the verified worker candidate installed, use a sealed multi-request JSONL with distinct prompt IDs. The original service argv is a JSON array for this exact r29 checkpoint, HMA enabled, FULL decode graph, no speculation, no prefix cache, and TP8.

```sh
python -m benchmarks.vllm_hma_geometry --model "$MODEL" --vllm-root "$VLLM_PACKAGE"
python -m benchmarks.vllm_hma_batch_producer launch --out "$P" --argv "$ARGV" --model "$MODEL" --weights-manifest "$MODEL/model.safetensors.index.json" --workload "$JSONL" --tokens 8 --execute
# In a second shell while P is serving:
python -m benchmarks.vllm_hma_batch_producer capture --out "$P" --url "$P_URL" --served-model "$ALIAS" --tokens 8
# Shut down P and confirm the eight GPUs are free before starting fresh D.
python -m benchmarks.vllm_hma_wave launch --cohort "$P/cohort.json" --out "$D" --argv "$ARGV" --model "$MODEL" --weights-manifest "$MODEL/model.safetensors.index.json" --execute
python -m benchmarks.vllm_hma_wave run --cohort "$P/cohort.json" --out "$D" --url "$D_URL" --served-model "$ALIAS"
```

P captures all prompt rows at its first decode boundary and keeps an independent native greedy suffix. D allocates fresh native host and device pages, restores full host history including the partial tail, writes allocated resident slots plus every index row, reads back all eight shards, and releases the wave through native async KVConnector completion. The runner requires real first-decode advancement, equal suffixes and a common TP8 full-wave Graph event. These qualification hooks collect diagnostic evidence; no clean timing has been measured here.

### Re-tokenizing held-out Open-SWE traces on CPU

Use each target's local immutable checkpoint and its serving tokenizer environment. GLM-5.1 uses its checkpoint Jinja template and tool schema; DeepSeek-V4 uses the vLLM DeepSeek-V4 chat renderer and encoder, including their native reasoning defaults. Projected long and short packs are selected independently of target output. Provide original structured scan rows with verified seals. An optional requests.jsonl only selects matching source tags and original prompt hashes; its token IDs are never decoded into text.

```sh
CUDA_VISIBLE_DEVICES='' python -m benchmarks.recode_open_swe \
  --family glm51 --checkpoint "$MODEL" --model-revision "$FULL_REVISION" \
  --source /job/openswe-lengths-paDcjL/data/scan /job/openswe-lengths-paDcjL/data/sealed - \
  --source "$OPEN_SWE_519_SCAN" "$OPEN_SWE_519_SEALED" /job/minimax-b8/sealed/requests.jsonl \
  --out "$PRIVATE/glm51-open-swe"
```

For DeepSeek-V4 use --family dsv4 and the matching checkpoint/revision. Default target intervals in Ki tokens are [8,12), [24,32), [48,64), [96,128). Override using repeatable --bucket LOW:HIGH in tokens. The context budget reserves one P boundary plus 512 D outputs. The private seal writes requests.jsonl, per-boundary acceptance/drop audit and manifest hashes for the source, tools, template/renderer and tokenizer files. Inputs exceeding the limit or outside the target intervals are recorded at their actual length. An unmatched short source is counted separately. Existing GLM SWE-agent private packs can be evaluated as a separate dataset under their original verified tokenizer; token-only records cannot supply DeepSeek-native chat turns.

### r29 GLM SM80 indexer and file format

The r29 CUDA SM80 FP8 paged MQA fallback uses 32-column tiles. The GLM export
and wave launchers now materialize the same pinned indexer and fused cache
writer for both services. The paged output stores include its actual width.
The CP1 fused writer, CUDA unfused writer and prefill gather use separate
index K and scale planes within a physical page. The SM80 reader and v2 SSD
codec now use that layout, including a partially occupied final page. Negative
padded slots skip both fused cache writes. Every P rank records its two
loaded-source digests and its D peer checks them before import. Recapture v1
GLM inputs with the same fixed input IDs to obtain a v2 snapshot and reference.

In the r29 image first run the installed operator gate on one idle A100.

```bash
python -m benchmarks.vllm_glm_indexer_sm80 --source /workspace/vllm-src/vllm --gpu-gate
```

The gate exercises a 35-column paged output, per-row guards, a negative
padding slot, native fused/unfused K writers, and three CUDA graph replays.
Source-only validation can omit `--gpu-gate`. Then use the existing GLM
batch producer and wave commands, retaining identical main BF16 precision,
model and attention implementation in both services. The operator gate
does not validate a whole-model native suffix or establish performance.
