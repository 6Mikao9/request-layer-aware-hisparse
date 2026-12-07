# vLLM MiniMax index writer 修复与同栈 teacher-forcing 一致性（2026-12-01）

A100-SXM4-80GB，仅 GPU 0–3 + NUMA0，TP4。本目录只保存聚合回执；原始 prompt、token、logits、Top-K 位置和 P 胶囊留在远端私有工作区。

## 1. index writer 跨页 stride 修复（kernel gate）

`_C_stable_libtorch.abi3.so` 中的 MiniMax index writer 以 `index_cache + slot * head_dim` 寻址，把 HMA 的跨页 gap 当成连续内存。修复后的 SM80 扩展 SHA-256 为 `99e6c411f6697ec5658e5038c7bfe44a5f5edc79f32e72f9f72f113ae2b9b8cf`，构建方式见 [接手备忘](../../docs/implementation/vllm-minimax-takeover-20261201-zh.md)。

| 扩展 | eager / CUDA Graph | `changed_guard_elements` | 是否复现 flat-stride bug | 回执 |
| --- | --- | ---: | --- | --- |
| 原始 `45e7c094…29be` | 均失败（`--expect-bug`） | 256 | 是 | [old](index-stride-gate-old-so.json) |
| 修复 `99e6c411…8cf` | BF16 与 `float8_e4m3fn` 均通过 | 0 | 否 | [new](index-stride-gate-new-so.json) |

## 2. Python adapter Bug 5 / Bug 6

[adapter-gpu-gate.json](adapter-gpu-gate.json)：未修补时分别复现 spill 后 host 为零（Bug 5）和块失效漏掉偏移（Bug 6）；修补后 spill DMA 与块失效均逐字节一致，`passes_adapter_gpu_gate = true`。修补位于 [vllm_minimax_host.py](../../benchmarks/vllm_minimax_host.py)。

## 3. 32 条 P 胶囊重生成审计

用修复后扩展重生成 32 条请求的 P 胶囊（TP4 × 60 层 = 7,680 个 index 文件）。`total_all_zero_files = 0`、`total_nonfinite_files = 0`、`global_min_nonzero_ratio = 0.999999`、`global_min_distinct_stored_vectors = 8409`、`all_pass = true`。逐请求行（含 prompt 哈希）未入库。 [摘要](p32-index-capsule-audit-summary.json)

## 4. 同栈 teacher-forcing：resident vs host

两臂使用相同 vLLM 镜像、相同修复扩展、相同 4 条请求（取自上面 32 条，其中两条距 128-token 页边界 5 / 8 token）和相同强制 token 序列，16 个 decode 步，`--no-async-scheduling`，`FULL_DECODE_ONLY` CUDA Graph（每 rank 15 个 graph 步 + 1 个 eager 步）。工具为 [vllm_minimax_teacher_parity.py](../../benchmarks/vllm_minimax_teacher_parity.py)。

| 臂 | placement | host-only 层行数 | resident 消费 | hot 消费 | 回执 |
| --- | --- | ---: | ---: | ---: | --- |
| Arm 1 参考 | `native-resident` | 0 | 245,760 | 0 | [import](teacher-parity-v2-arm1-import.json) · [merge](teacher-parity-v2-arm1-merge.json) |
| Arm 2 候选 | `native-host` | 8,878,080 | 18,685 | 227,075 | [import](teacher-parity-v2-arm2-import.json) |

两臂进程内实际加载的扩展 SHA 均为 `99e6c411…8cf`（[arm1](teacher-parity-v2-arm1-loaded-so.json) · [arm2](teacher-parity-v2-arm2-loaded-so.json)），4 条请求各生成 16 个 token。

门禁结果（[parity-summary](teacher-parity-v2-summary.json)）：

- 全词表 logits：64 行 × 200,064 = 12,804,096 个值，`max_abs_error = 0.0`，`argmax_mismatch_rows = 0`，`float32_bitwise_mismatch_rows = 0`。门槛为 `1e-3`，实测为逐比特一致。
- 有序逻辑 Top-K：`index_selected` 与 `attention_consumed` 两个采集点各 15,360 行，有序不一致、集合不一致和非法 ID 计数均为 0，`min_jaccard = 1.0`。
- `passes_teacher_parity = true`，`passes_bitwise_parity = true`。

运行结束后 8 张卡均为 0 MiB / 0%，无残留计算进程。

## 适用边界

- 只证明同一 vLLM 栈内 host 路径与 resident 路径在 B=4、16 步上输出一致；不是跨引擎（vLLM vs SGLang）对照，也不含性能数据。
- 4 条请求、单次运行，未覆盖更长 decode 或更大 batch 下的 slot 复用。
- `min_distinct_layer_selections = 55`，说明逐层选集不再是此前 C31 中“60 层全相同”的异常状态。
