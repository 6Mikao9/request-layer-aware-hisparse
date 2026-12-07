# GLM-5.3 动态逐层卸载：实现、真机入口与回执

对应 [issue #19](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/19)，起点是原型提交 [d071ff0](https://github.com/6Mikao9/request-layer-aware-hisparse/tree/d071ff0f6ae6f3ee6a5b5d185c94772c0f74e293)。

本分支交付 GLM-5.3-W4A8 在 r29 vLLM 上的运行时分档卸载：冻结 manifest、逐层 KV 布局、迁移控制面、逐层路由、按档 CUDA Graph、引擎 drain、TP8 真机入口和回执校验。所有结论只来自 CPU 测试和对公开固定源码的核对，A100 上一项都没有跑过。真机切换、Graph replay、组合优化生效和 clean 性能都还没有回执，这一版不能进正式实验结果。

## 冻结策略

`runtime/vllm_glm_dynamic_manifest.py` 生成并校验唯一的 manifest，`schema` 为 `glm53-dynamic-manifest-v1`。

- **拓扑**：按 checkpoint 的 `index_topk_freq`、`index_skip_topk_offset` 或 `index_topk_pattern` 推出每层的 owner，写法与固定版 `deepseek_v32/attention.py` 相同；有 `indexer_types` 时两者必须一致。结果必须是 21 个 owner、57 个 follower，其中 19 个 owner 各带三个 follower，L0、L1 单独成组。
- **follower 顺序**：同组从离 owner 最远的层开始，同一深度的跨组并列按物理层号降序。前 12 层是 `77, 73, …, 33`，`[2,3,4,5]` 组按 5、4、3 卸载。沿用 `vllm_layer_policy.reverse_shared_followers_order`，与 TP4 固定 S6 的 `[4,5,8,9,12,13]` 同一规则。
- **owner 顺序**：S57 之后才卸载 owner，按 `glm53-owner-miss-v1` 表里的 miss 率升序，同值按层号升序，manifest 记录表的 SHA-256。仓库里没有 GLM-5.3 的逐 owner miss 数据。不给表时 owner 按层号排序，manifest 标 `formal=false`，preflight 的 `owner_order_measured` 判为失败，这样的结果不能当正式结果。
- **档位**：`[0,12,24,36,48,57,63,69,74,78]`，共十个状态，步长依次为 12、12、12、12、9、6、6、5、4。S57 必须是档位，S78 是全卸载。每档在 `tier_masks` 里落成真实的层掩码。
- **阈值**：默认 `dwell_steps=16`。`reserve_blocks` 取一次 C 批次跨页的块数（C9 为 9×81=729），`low_watermark_blocks` 取两倍，`max_up_tiers=2`。
- **开关**：MiniMax 已实现的优化默认全开，见下文对照表。
- **摘要**：`digest` 是 canonical JSON 的 SHA-256。启动必须同时给出文件和 `VLLM_GLM_DYNAMIC_CONFIG_SHA256`；固定 GLM 摆放和 MiniMax 动态配置与它互斥。

带规划输入构建时，manifest 附每档容量表（默认工作基线：22,764,257,280 B/rank、112 GiB host、C9）：

| 档 | S | 每 64 token 页的 GPU 块 | 每请求热区与尾页块 | C9 时单请求最长上下文 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 81 | 0 | 27,008 |
| 2 | 24 | 57 | 1,584 | 36,608 |
| 5 | 57 | 24 | 3,762 | 81,216 |
| 9 | 78 | 3 | 5,148 | 620,288 |

表按卸载层释放全部可回收页估算，实际释放量由压力决定。

另外两种对照 manifest 共用同一个入口：`--random-seed N` 生成冻结随机顺序（角色内随机，follower 仍在 owner 前，`formal=false`）；`--hold-tier --initial-tier t` 生成同布局固定档，只回收、不换档。同 S 的固定摆放对照用 `benchmarks.vllm_glm_dynamic_run fixed-manifest` 生成。

## KV 布局

原生构建按选择单元把四层放进同一个 resident 组和 hot 组，块步长 294,912 B，页只能四层一起释放。档位按单层移动，所以 `runtime/vllm_glm_dynamic_layout.py` 在原生结果上重排：

- 每层一个 resident 组、一个 hot 组，块步长是一个 64 token 的 MLA 页，73,728 B（1,152 B/行）。
- 21 个 index 页（每页 8,448 B）拆成 3 组，每组 7 个，放进同一步长。
- resident 和 hot 视图在同一偏移别名同一块 GPU slab，HiSparse 绑定检查照常通过。
- 工作基线下有 308,760 块。全驻留时每 64 token 页占 81 块，即 5,971,968 B；原生布局占 21 块，即 6,193,152 B。
- 行号最大为 19,760,639，在 int32 范围内；字节偏移超过 2^31，SM80 MLA 必须用 int64 地址。布局回执写明这两点。

逐层分组意味着 160 个 KV 组，调度器每步的 Python 开销比原生 41 组大。在 async scheduling 下这部分应与 GPU 重叠，需要真机确认。

## 迁移

`runtime/vllm_glm_dynamic_coordinator.py` 是 MiniMax 协调器的移植。原来的 tranche 改成按冻结顺序的“位置”，每个位置一层。

- **升档**：只释放已有有效 host 副本的页。缺副本的页先发不释放的 spill，所有 rank 回报完成后，在 barrier 上释放并激活 hot，最后提交新档，新路由随下一步的命令下发。spill 等待超过 120 秒时放弃本次升档（`spill_deadline_exceeded`），旧档继续生效。
- **降档**：一次降一档。为该档所有层的 host-only 页预留目标块，`RestorePage` 随下一步下发，各 rank 拷贝前后各投一次票。拷完的页按准确的页、块和请求状态采纳后，再释放该档的 hot 区并提交。
- **失败**：任一 rank 拷贝失败时，所有 rank 都上报失败标记（`restore_failure_marker`）。调度端释放预留块、保持旧档，记 `worker_restore_failed`。各 rank 结论不一致时直接停止 worker 组。容量不足时不换档，并写 `glm_dynamic_hold` 回执说明原因。
- **受控触发**：`VLLM_GLM_DYNAMIC_FORCE_PLAN` 指向 `glm53-dynamic-force-plan-v1`，内容是“第 N 个调度步切到第 t 档”的列表，文件同样用 SHA 钉住。到点后先让队列排空，在 barrier 上执行。强制升档会释放新入档各层全部可回收的页，强制降档会恢复全部 host-only 页，以此证明真实的 payload 移动。

## 路由与 Graph

`runtime/vllm_glm_dynamic_route.py` 让每层注册一个独立的原生 HiSparse index 组，同时保留 resident 和 hot 两个视图。共享索引的 follower 读 owner 的逻辑 Top-K。当前档下：

- **常驻层直读**：用本层 resident 块表把逻辑 Top-K 转成行号，跳过 resolve。
- **卸载 follower**：在 owner 的 attention 里，Top-K 一就绪就在侧流上 resolve 和 gather，follower 的消费点只等待自己的事件。plan 必须在同一个 capture 段内消费完，否则报错。
- **卸载 owner**：走原生 swap-in。

接入点沿用固定 GLM overlay 的三个锚点（注册、`_forward_bf16_kv`、`convert_decode_logical_to_physical_topk`），只把导入目标换成本模块。

`runtime/vllm_glm_dynamic_graph.py` 为每档单独捕获一套 FULL decode 图，各用一个 pool。replay 按 worker 接受的路由选图：未捕获的档或 bucket、或 KV 绑定已替换（`HiSparseConnectorWorker.initialize` 发布新的绑定代数），都直接报错。breakable 和 piecewise decode 图会被拒绝，因为侧流 plan 和事件不能跨 capture 段。纯 decode 批没有对应 bucket 时写 `glm_dynamic_graph_miss`。Graph 显存不够时，按 C 点分别启动和测量，每个 C 点仍带全部优化和动态能力。

## MiniMax 功能对照

| MiniMax 功能 | GLM 上的实现 | 默认 |
| --- | --- | --- |
| async scheduling、按档捕获与路由、动态上下档 | 引擎 drain 补丁沿用固定 `engine/core.py`（与公开固定版同 SHA）；按档 Graph；回执记录实际生效的 async、并发和 Graph 设置 | 开 |
| `active_reclaim_inflight_native`、`restore_count_short_circuit`、`candidate_page_linear_scan` | 原样移植，线性扫描仍钉住管理器源码 SHA；测试覆盖它与原生候选选择一致 | 开 |
| `exact_sealed_hot_demand`、真实缺口才批量回收、`sealed_decode_page_fence` | 原样移植。margin 按相同字节数从 MiniMax 的 128 块换算为 569 个 GLM 块，只是校准起点 | 开 |
| sealed 热池预热、提前备份 | 3 个请求、8 页沿用 MiniMax 起点，需按 GLM 的导入、NUMA 和带宽复核 | 开 |
| P1 verified resident backing 与 decode-boundary publication | `benchmarks/vllm_verified_resident_backing.py` 按启动配置取几何（GLM：TP8、78 层、64 token）；能识别 `VLLM_GLM_DYNAMIC_CONFIG`，并核对环境键与 manifest 开关一致 | 开 |
| 精确跨层预取与按层直读 | 见上一节 | 开 |

原型的环境键不一致问题：MiniMax publisher 只认 `VLLM_DYNAMIC_LAYER_CONFIG`，GLM 启动在 publisher 里因此没有对应模式。现在启动前就检查 `VLLM_HMA_VERIFIED_RESIDENT_BACKING`、`VLLM_HMA_PUBLISH_BACKING_AT_DECODE_BOUNDARY` 与 manifest 开关是否一致，不一致直接拒绝启动。

## 真机入口

固定输入：完整 GLM-5.3-W4A8 checkpoint 与权重索引、同一份 TP8 封存 P cohort（C9）、镜像 `sha256:c2914767…`、kit 的 r29 vLLM、BF16 KV、`torch-exact-score-id-v1` 索引选择。下面的路径都是占位：

```bash
M=$OUT/glm53-dynamic.json
python -m runtime.vllm_glm_dynamic_manifest build --checkpoint-config $MODEL/config.json \
  --owner-miss $MISS --gpu-kv-bytes 22764257280 --host-pool-gib 112 --concurrency 9 --out $M
python -m benchmarks.vllm_glm_dynamic_run plan --manifest $M --out $OUT/force-plan.json
python -m benchmarks.vllm_glm_dynamic_run preflight --manifest $M --force-plan $OUT/force-plan.json \
  --vllm-root $VLLM_PKG --model $MODEL --weights-manifest $MODEL/model.safetensors.index.json \
  --cohort $P/cohort.json --image-digest $IMAGE_ID --indexer-variant torch-exact-score-id-v1 \
  --out $OUT/preflight.json
python -m benchmarks.vllm_glm_dynamic_run argv --manifest $M --base $BASE_ARGV --out $OUT/argv.json
mkdir -m 700 $OUT/closed-loop
eval "$(python -m benchmarks.vllm_glm_dynamic_run env --manifest $M --receipts $OUT/closed-loop \
  --force-plan $OUT/force-plan.json)"
python -m benchmarks.vllm_hma_wave launch --cohort $P/cohort.json --out $OUT/closed-loop/d \
  --argv $OUT/argv.json --model $MODEL --weights-manifest $MODEL/model.safetensors.index.json --batch 9 --execute
python -m benchmarks.vllm_hma_wave run --cohort $P/cohort.json --out $OUT/closed-loop/d \
  --served-model $ALIAS --batch 9
cp $OUT/closed-loop/d/reference-check.json $OUT/closed-loop/
python -m benchmarks.vllm_glm_dynamic_run verify --run $OUT/closed-loop --manifest $M \
  --force-plan $OUT/force-plan.json
```

默认受控序列是 `1,2,1,0,2,5,6,9,8,7`：先在 follower 邻档往返，再穿过 S57 进入 owner 档和 S78，然后降回。从第 64 个调度步开始，每 64 步切一次。preflight 会跑全部 CPU 回归，并在有 vLLM 的环境里经 overlay 导入全部钉住的模块。

closed loop 通过后，用同一份 argv、预算、P 和 C 跑 clean 臂：动态臂不带 `--force-plan`，原生 Hybrid 臂不设置 `VLLM_GLM_DYNAMIC_CONFIG`。两者都加 `--mode clean --output-policy fixed-512`。最后执行 `summarize`。

**快速停止**：`verify` 的 `first_failure` 给出第一个失败的检查、rank、epoch 和档位，token 首差会给出 D 序号。遇到以下情况先停下来修对应路径，再重跑最短闭环，不要扩大并发或长跑：绑定失败、rank 路由分歧、restore 票数不一致、Graph 未命中、token 首差、async 实际未开。需要定位时另开短 profile，不要把带诊断的数据填进 clean 表。

## 回执

接收端的所有进程都写到 `VLLM_GLM_DYNAMIC_RECEIPTS` 目录：

| 文件 | 事件与要点 |
| --- | --- |
| `install-<pid>.jsonl` | manifest digest、文件 SHA、强制计划 digest |
| `scheduler.jsonl` | `glm_dynamic_layout`（块数、步长、int64 偏移）；`glm_dynamic_bind`；`glm_dynamic_engine_runtime`（实际 async、`max_num_seqs`、Graph 模式和 bucket）；`glm_dynamic_transition`（propose/commit/abort、原因、耗时、释放与恢复的块和页、in-flight 回收统计）；`glm_dynamic_hold`；sealed 预热、备份、page fence；P1 发布 |
| `worker-rank-<r>.jsonl` | `glm_dynamic_route`（每次换档、hot 状态重置的层、上一 epoch 的换入字节）；`glm_dynamic_graph_capture`（每档的直读、预取、原生层数）；`glm_dynamic_graph_replays`（每个 epoch 各 bucket 的 replay 次数）；`glm_dynamic_graph_miss`；`glm_dynamic_restore` |
| `closed-loop.json` | `verify` 的逐项结论和第一个失败 |
| `summary.json` | 公开聚合数据，不含请求 ID、prompt 或 token |

## 当前状态

| 项 | 状态 | 说明 |
| --- | --- | --- |
| CPU 测试 | 通过 | 本分支新增的 73 项加原有 GLM 测试；无 torch 的 macOS 环境 |
| 容器安装验证 | 未运行 | 本机没有 r29 vLLM；kit 镜像里 `preflight` 会做 |
| 真机 correctness | 未运行 | 需要 A100 TP8 |
| Graph replay | 未运行 | 同上 |
| 组合优化生效 | 未运行 | 同上，看 `switch_activity` |
| clean 性能 | 未运行 | 另需实测的 owner miss 表 |

目前阻塞的文件和环节：

1. **封存 P 导入逐层布局**：kit 私有的 GLM PD 适配（固定 overlay 引用的 `benchmarks.vllm_glm_layer_pd`）是否支持每层一组的 resident 布局和拆开的 index 组，需要在 kit 里确认。
2. **P1 的 worker 侧见证**：kit 的 wave connector 只在 MiniMax TP4 上生成 `verified_resident_host_backing`（参考快照 `reference/minimax-dynamic/benchmarks/vllm_hma_wave_connector.py`）。GLM 要放开这个门槛，并调用 `host_backing_witness(..., layers=78, page=64)`。
3. **接收端**：公开的 `benchmarks/vllm_hma_wave.py` 只把 staged admission 用于 TP4 MiniMax，GLM 走的是 GLM-5.1 的 preflight。GLM-5.3 TP8 的 staged 接收要用 kit 的版本。sealed 系列优化只有在 staged admission 放开 cohort 之后才会生效。
4. **同前缀 logits**：动态 overlay 保留了 kit 的 `VLLM_GLM_TEACHER_PARITY` 钩子（私有模块），`verify` 本身只核对 token 首差。
5. **owner miss 表**：没有实测表时，owner 档的顺序是临时的。
6. **性能风险**：每个卸载层各自 resolve。S78 每步要 78 次，原生是 21 次。侧流能盖住多少要看 profile。
