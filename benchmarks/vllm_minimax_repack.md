# MiniMax r29 native TP4 to TP8

Run in the pinned vLLM image. Preserve the native HMA options in the original vLLM argv JSON and use the same checkpoint, tokenizer, cache format and GPU generation for P and D. Set MODEL, WEIGHTS, ARGV, INPUTS and SSD to the deployed model directory, attested weights manifest, argv JSON, sealed private JSONL list of at least two requests and private SSD directory. Set ALIAS to the served model. Each launch uses a new output directory.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m benchmarks.vllm_hma_batch_producer launch --tp 4 --argv "$ARGV" --model "$MODEL" --weights-manifest "$WEIGHTS" --workload "$INPUTS" --out "$SSD/p4" --output-policy fixed-512 --execute
# In another shell, once the local producer is ready.
python -m benchmarks.vllm_hma_batch_producer capture --served-model "$ALIAS" --out "$SSD/p4" --output-policy fixed-512
```

After P capture finishes, stop its server and workers. Run the conversion in the same filesystem namespace as the cohort's recorded absolute paths. A failed conversion leaves no published output. The converted sibling ranks share immutable files by hard link. The original files remain independent.

```bash
python -m benchmarks.vllm_minimax_repack --vllm-source /workspace/vllm-src/vllm --cohort "$SSD/p4/cohort.json" --out "$SSD/candidate8"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m benchmarks.vllm_hma_wave launch --mode qualify --output-policy fixed-512 --argv "$ARGV" --model "$MODEL" --weights-manifest "$WEIGHTS" --cohort "$SSD/candidate8/cohort.json" --out "$SSD/d8" --execute
# In another shell on the same server.
python -m benchmarks.vllm_hma_wave run --mode qualify --output-policy fixed-512 --served-model "$ALIAS" --cohort "$SSD/candidate8/cohort.json" --out "$SSD/d8"
```

The converter checks 60 layers, four KV heads, 128 head dimension, 512 B main and 256 B index per token per layer, four real receipts and an independently generated greedy continuation for every nonterminal request. It verifies the SHA-256 and length of every source region. All four index-K regions must agree byte for byte in each layer. The pinned linear loader replicates main KV shard r to target ranks 2r and 2r+1; index-K is replicated across all ranks. The producer layout digest is carried forward so D independently checks its actual registered shape, strides and dtype. A live D must pass all rank reads, allocation, graph/scheduling checks and compare the full suffix and termination with the independent native reference. The converted artifact alone has no benchmark qualification.

The TP4 launch writes tp4-model-preflight.json with the total size of the actual safetensors shard files and their average per rank, where a weights index is present. This is a storage estimate. Replicated weights, quantization expansion, activations, graph pools and HMA allocations affect service fit. Confirm weight loading, live service readiness and the longest complete P export on four GPUs with the chosen quantization backend before reporting TP4 viability.

## One native continuation per request

For fixed-512 comparison, add `--reference-mode native-continuation` to the producer launch above. The capture command reads this mode from launch.json. Each original prompt returns 513 native outputs with ignore_eos=true. The rank capture hook persists the cache and first sampled token before the next native forward. Outputs 2 through 513 form the independent control for the 512-token SSD-restored D run. Add `--cross-check-first` at launch to repeat the first request's boundary-plus-prompt control once. The default `--reference-mode dual-prefix` performs that second control on every request. Producer graph capture is B1 in both modes. An argv limit smaller than the true longest prompt plus 513 tokens causes launch-plan rejection.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m benchmarks.vllm_hma_batch_producer launch --tp 4 --argv "$ARGV" --model "$MODEL" --weights-manifest "$WEIGHTS" --workload "$INPUTS" --out "$SSD/p4" --output-policy fixed-512 --reference-mode native-continuation --cross-check-first --execute
python -m benchmarks.vllm_hma_batch_producer capture --out "$SSD/p4" --served-model "$ALIAS" --output-policy fixed-512
```

To stop submissions at a request boundary, create `$SSD/p4/STOP_AFTER_CURRENT` while capture is active. After the driver returns, `completed-cohort.json` lists only certified requests in plan order and can be passed to the repacker in place of cohort.json. Each reference includes a digest of every rank receipt. The planned full cohort is published as cohort.json only after its last request succeeds. To continue on the same running native service, remove the stop marker and rerun the same capture command. The driver verifies saved references against the request identity and rank receipts before skipping completed requests. Run a single capture driver per service and use a fresh output directory for a different plan.
在同一个私有共享文件系统上，`--link-sealed` 会将已封存的 TP4 区域文件硬链接到对应的两个 TP8 rank，并逐字节重新计算 SHA-256。该模式避免为每条长请求再写一份 KV。接收端以只读方式挂载已封存的区域，导入仍校验内容和目标行。跨文件系统使用默认的复制模式。
