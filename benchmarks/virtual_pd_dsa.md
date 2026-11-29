# GLM-5.1 sequential file P/D on the same TP topology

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
