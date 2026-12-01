# Native vLLM r29 DeepSeek-V4-Flash file PD

The same-TP fully resident path and the isolated C4 Hybrid overlay are candidates for TP8 hardware qualification. Both use a native fully resident P. The Hybrid D loads five pinned r29 modules from process-private generated source files, keeps the engine's HMA selection, hot pool and reclaim policy, and checks the worker's loaded module digests on every import. Record it as an r29 overlay result. The unmodified r29 Hybrid D still rejects this file import.

The DSV4 worker uses the deployed model's compress_ratios and registered module identities. It enumerates the SWA cache of every layer, separate C4/C128 main and compressor states, and each C4 indexer's K/scale cache and compressor state. P reads the final prefill boundary before the next decode forward. The request input, checkpoint, tokenizer, first token and layout must agree across TP8. SWA / compressor windows come from each layer's actual spec. C128, index and packed FP8 pages preserve the model's physical payload and scale planes. C4 plain BF16 rows use the native compressed position. The receiver verifies each region after relocation and releases only after the complete wave succeeds.

## Original checkpoint and first TP8 request

The original checkpoint revision is 60d8d70770c6776ff598c94bb586a859a38244f1. Its 46 safetensors shards total 159,617,149,040 bytes. The official index maps 69,187 tensors. The five pinned metadata files bring the total to 159,628,890,287 bytes. The original index/config describe 43 layers, 256 routed experts, FP4 expert weights and FP8 block-scaled linear weights. Run the mount check inside the same r29 namespace as the P/D workers. Use an existing byte-hash attestation when available. To generate one, use python -m benchmarks.pd_checkpoint_manifest --help for the sequential hash reader.

```bash
export MODEL=/mnt/adminserver-nfsrdma/Model/DeepSeek-V4-Flash-60d8d707
export ALIAS=v4-flash
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_BREAKABLE_CUDAGRAPH=1
python -m benchmarks.vllm_dsv4_model_preflight --model "$MODEL" --vllm-source /workspace/vllm-src/vllm --host-pool-gib 16 --out "$SSD/v4-plan" --weights-manifest "$WEIGHTS"
export RESIDENT_ARGV="$SSD/v4-plan/resident-argv.json" HYBRID_ARGV="$SSD/v4-plan/hybrid-argv.json"
```

Use one real tokenizer-sealed request in INPUTS for the initial run. Pass **--batch 1** to both wave launch and wave run commands below for this cohort. B1 establishes model loading, complete P/D state transfer and one-request graph replay. Use a larger sealed cohort for the batching comparison. Original shard storage averages roughly 18.6 GiB per rank across eight ranks. Actual live weights, MoE packing, replicated state, prefill activations, HMA and graph capture must fit the measured device memory. The single-device C4 ABI replay does not load the MoE weights.

## Resident TP8 hardware gate

Use the installed, source-verified r29 SM80 worker, identical weights/tokenizer, and a private SSD in a shared filesystem namespace. Set MODEL, WEIGHTS, SSD, INPUTS and ALIAS. RESIDENT_ARGV must contain a working native graph-enabled V4 serve command with HiSparse disabled on both workers. On SM80 run the installed reference/candidate sparse selection gate before the full model. The installed-manifest option requires the corresponding qualified SM80 overlay to be loaded by the interpreter.

```bash
python -m benchmarks.vllm_sm80_sparse_gate --device cuda --installed-manifest "$SM80_MANIFEST"
python -m benchmarks.vllm_hma_batch_producer launch --tp 8 --model "$MODEL" --weights-manifest "$WEIGHTS" --argv "$RESIDENT_ARGV" --workload "$INPUTS" --out "$SSD/v4-p" --reference-mode native-continuation --cross-check-first --output-policy fixed-512 --execute
# From a second shell against that same producer.
python -m benchmarks.vllm_hma_batch_producer capture --out "$SSD/v4-p" --served-model "$ALIAS" --output-policy fixed-512
```

Wait for the completed cohort, stop all P workers, and start D.

```bash
python -m benchmarks.vllm_hma_wave launch --cohort "$SSD/v4-p/cohort.json" --out "$SSD/v4-d" --model "$MODEL" --weights-manifest "$WEIGHTS" --argv "$RESIDENT_ARGV" --mode qualify --output-policy fixed-512 --execute
python -m benchmarks.vllm_hma_wave run --cohort "$SSD/v4-p/cohort.json" --out "$SSD/v4-d" --served-model "$ALIAS" --mode qualify --output-policy fixed-512
```

Verify all eight rank receipts, the actual full-batch graph steps, no scheduled prompt tokens and all 512 restored greedy outputs against the native control. The aggregate import evidence identifies the receiver as resident. The sparse gate checks installed kernels on controlled inputs; per-layer equality of selection for the full live model has not been demonstrated.

## Hardware gates for the corrected SM80 C4 Hybrid

Use the candidate SM80 consumer backend and the deployed **fp8_ds_mla** V4 model. The Hybrid argv must enable the native HiSparse configuration; use the same model/cache precision and graph settings as the resident P. Use fresh snapshots after switching to the canonical C4 record schema. Verify ABI generation and the installed single-device CUDA graph gate before TP8 qualification:

```bash
python -m benchmarks.vllm_dsv4_abi --source /workspace/vllm-src/vllm
python -m benchmarks.vllm_dsv4_abi_scheduler_gate --source /workspace/vllm-src/vllm
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.vllm_dsv4_abi_gpu_gate
python -m benchmarks.vllm_hma_wave launch --v4-hybrid-overlay --cohort "$SSD/v4-p/cohort.json" --out "$SSD/v4-hybrid" --model "$MODEL" --weights-manifest "$WEIGHTS" --argv "$HYBRID_ARGV" --mode qualify --output-policy fixed-512 --execute
python -m benchmarks.vllm_hma_wave run --cohort "$SSD/v4-p/cohort.json" --out "$SSD/v4-hybrid" --served-model "$ALIAS" --mode qualify --output-policy fixed-512
```

The first GPU gate checks the installed V2 slot kernel across three CUDA Graph replays, including a new page and the first quartet after an unaligned boundary. It also checks actual scatter, FP8 dequantization and BF16 rope numerically. The model wave then requires all rank readbacks, loaded worker ABI digests, actual full-graph decode and all 512 native output IDs. Use the physical host-only row count to verify that the pressure point actually exercises host-backed history. Keep the clean timing run in a separate process with the same overlay and cohort. The BF16 CPU page-transfer test covers transport; this SM80 Hybrid worker currently requires packed FP8.

## Native defects addressed by the overlay

- In v1/core/kv_cache_utils.py, append_hot_group creates a HiSparseResidentSpec whose block size counts compressed states. In v1/core/single_type_kv_cache_manager.py, allocate_host_import_blocks places the tail at ceil(raw prompt length / resident block size) - 1. A length of 259 with 64 C4 states per block allocates table entry 4. The last complete compressed record is number 63, which uses entry 0, and the next completed quartet uses entry 1. An installed long-history HMA decoder needs correctly allocated C4 entries for subsequent generated quartets too.
- In v1/worker/gpu/attn_utils.py, bind_cache takes the resident group's V2 slot_mappings directly. The CP1 block_table.py slot computation indexes by raw token position. In models/deepseek_v4/compressor.py the HiSparse write_target replaces the C4 mapping computed by get_compressed_slot_mapping, which numbers a record by closing position divided by four. This also affects short histories once another quartet closes.
- In common/ops/cache_utils.py, each FP8 page has all 576-byte payloads followed by the eight-byte scale rows. Native compressor mirroring uses a flat row_width reshape and index copy. Qualifying the Hybrid requires proving that host gather, resident/hot writes and reads all agree on the two planes, including across pages with different state counts. The rank-local BF16 transport test exercises split HMA destinations only on valid supplied maps.

The overlay counts raw tokens in scheduler allocation and compressed records in DMA ranges. The V2 slot kernel writes a destination only for closing quartets and uses the model's physical state span. P reorders each native C4 payload/scale pair into a canonical 584-byte record on SSD. D loads these records into host and resident C4 destinations. New records come from the original compressor and quantizer operating on aligned one-state scratch pages. A masked Triton scatter changes only the newly closed records. The SM80 C4 attention reader decodes the selected records using their attached scales; SWA and C128 retain the native packed-page path. All CPU validation is independent of serving results. The CPU suite covers short and non-aligned boundaries, C4/C128 enumeration, rolling tails, index regions, padded host storage, FP8 plane preservation, physical relocation, and rejection of the raw-token tail. No GPU result is claimed.
## Fixed Open-SWE B1 qualification

Run the plan inside the r29 container with the V4-native private pack created by
`benchmarks.recode_open_swe --family dsv4`. Set `INPUT_SHA256` to the selected
held-out row's `input_sha256`, and reuse it for both D arms. The CPU stage
checks the public checkpoint revision and shard attestation, tokenizer files,
private workload and boundary seals, actual model and KV ABI source hashes.
Use a fresh private SSD directory for the plan.

```bash
export V4_RUN="$SSD/v4-b1"
CUDA_VISIBLE_DEVICES='' python -m benchmarks.vllm_dsv4_b1 plan --out "$V4_RUN" \
  --model "$MODEL" --weights-manifest "$WEIGHTS" --vllm-source /workspace/vllm-src/vllm \
  --pack "$V4_OPEN_SWE_PACK" --input-sha256 "$INPUT_SHA256" --host-pool-gib 16
python -m benchmarks.vllm_dsv4_b1 p --out "$V4_RUN"
python -m benchmarks.vllm_dsv4_b1 resident --out "$V4_RUN"
python -m benchmarks.vllm_dsv4_b1 hybrid --out "$V4_RUN"
```

The last three commands require the exclusive eight-device allocation and port
8000 in the r29 namespace. Each starts one service, checks the native client,
stops its process group and waits for the devices to become idle. Both D arms
consume the same v2 P artifact. A failed D can use a fresh directory with
`--attempt 2` and retain the P capture. Each successful D leaves a
`b1-qualified.json` next to the per-rank receipts. Qualification requires
every one of the 512 suffix steps in a B1 full decode graph on all eight ranks,
an exact match with the P control, and a positive restored host-only count
on every Hybrid rank. This is same-engine SSD relocation in vLLM. SGLang's V4
snapshot and pool layout require its own P and D.
