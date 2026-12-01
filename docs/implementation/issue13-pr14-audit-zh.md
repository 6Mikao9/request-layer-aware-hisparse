# Issue #13 逐层 HiSparse 验收与优化指南

核查基线为 2026-11-28 合并的 #14，提交 `c0dcb765`。PR 实现了压力控制、全局分层、两种 Graph 路由和 PD decode 准入。当前分支另加了 SLO 校准保护、明确的逐层排序来源和顺序式虚拟 PD 验证入口。要回答部署问题，仍需在同一模型、相同物理预算和相同请求轨迹上测出哪些压力点适合固定分层，哪些压力变化足以抵消动态切换的开销。[Issue 正文](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13) · [原 PR](https://github.com/6Mikao9/request-layer-aware-hisparse/pull/14)

## 11 月 29 日核实的实机与源码结果

| 运行范围 | 已观察到的结果 | 仍待测量 |
| --- | --- | --- |
| vLLM `0.29.0+hisparse` 的本机 r29 适配，MiniMax-M3.1-Flash，8×A100 TP8 | K/V 实际为 BF16。HMA 日志记录了 host 和 hot 池创建，八个 rank 均完成 Graph capture。`/v1/chat/completions` 返回 HTTP 200，201 个输入 token 生成了 4 个输出 token。 | 此次设置为 hot 4096、`max_num_seqs=1`、`capture_sizes=[1]`。这条短请求可以验收服务启动及生成；自然 miss、实际回填字节、较高并发下的 Graph replay、与同版本全驻留的输出一致性和 SLO goodput 都需有各自的回执。 |
| SGLang 弹性组件，单张 A100 | `runtime.cuda_elastic_gate` 的 VMM、路由核和搬运三组检查全部通过，VMM 使用了 FABRIC 回退路径。覆盖的搬运含 token 行和原生打包 C4 记录。[门禁实现](../../runtime/cuda_elastic_gate.py) | TP8 模型服务中的跨 rank 切级、PD 导入后的正确输出、真实压力下的容量复用和性能。V4 全 BF16 C4 仍是独立实现项。 |
| 固定源码与本地 CPU 回归 | 固定源文件校验 58/58 项匹配。该轮本地 CPU 套件报告 371 项，另记 4 项因 clang 条件跳过。[固定来源](../../runtime/PROVENANCE.json) | CPU 覆盖与单卡门禁均不提供模型服务延迟、吞吐或跨引擎性能差值。 |

## 当前实机评估进度

| 评估项 | 状态 | 实机证据及验收边界 |
| --- | --- | --- |
| MiniMax 同 TP4 虚拟 PD、A/B/D/E 固定 B8 | 固定工作量诊断完成 | 同八条真实 agent 输入，每条 512 个新 D token。最慢 rank 的 CUDA 窗口中，A 全驻留最快，为 407.47 token/s，B 为 292.40、D 为 385.52、E 为 367.85。A 后缀 8/8 与 B 一致，独立原生参考待验。D/E 各有 8/8 条后缀与 B 分歧。 |
| MiniMax E smooth 与 Nsight 时间线 | 部分完成 | 修复首 chunk 映射后，SM80 gate 通过 6 次 Graph replay。E 固定 level 1 的整模复跑达到 367.85 token/s，8/8 后缀分歧。B/D 第 33–64 步的 128 个 rank-step 覆盖均通过核验，描述性 forward span 中位数为 26.630 / 21.084 ms，对应 swap/route 核时长和为 4.525 / 0.385 ms。动态重映射、完整回填和因果归因仍待验证。 |
| 三模型虚拟 PD 与跨引擎对照 | 部分完成 | DeepSeek-V4 TP8 resident 单请求完成文件导入与 512 个 D token，首次分歧在第 7 个 D token。GLM-5.1 的 SM80 算子完成 A100 图回放，整模未验证。MiniMax TP4 vLLM Hybrid C 仍待完成。 |
| 动态策略与正式性能比较 | 未验证 | 仍需三档压力与切换轨迹、重复轮次，以及相同物理预算和延迟门槛下的可持续并发与 SLO goodput。固定 B8 的快照不涵盖这些指标。 |

[完整跑次记录与历史失败](../../results/pr14-a100-20261129/README.md)

## 截图七项核查

| 项目 | 合并版与本分支可核查的状态 | 还需什么证据 |
| --- | --- | --- |
| 1. SLO 代价模型 | 合并版用换入核时间拟合 miss 数，MiniMax 截距取到 0。当前分支引入 A100 B1 原生融合换入核中位数 4.096 µs 作低负载先验，可按级别、batch、上下文登记实测 TPOT 上界。只给 TPOT 目标时，预测仍属启发式。 | 固定相邻级别、同请求交错重放，量出客户端 TPOT p95 和预测残差；用独立轨迹验证上界和违反率。指定了实测表却未覆盖的工作点，控制器应拒绝继续卸载。门槛包括启动后 B1 的推进，SLO 需以实际达标率报告。[策略实现](../../runtime/elastic_policy.py) |
| 2. DeepSeek-V4-Flash 的 BF16 KV | 固定 SGLang 的 HiSparse C4 池支持原生打包页，每条记录含 FP8 NoPE、BF16 RoPE 和 scale，共 584 B。实验目标中的全 BF16 主 KV 仍缺实现。 | 增加 BF16 C4 的 host/device 池、页与记录格式及搬运核，验证压缩器、indexer、attention 和 PD 导入读取一致；记录池的实际 dtype、每条字节、页 stride 和 GPU 正确性。[所需权重和 KV 格式](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7214445783) · [原生布局限制](../../runtime/elastic_device.py) |
| 3. PR 正文标注复用来源 | #14 正文提到设计文档内有 reused work。可核对的具体复用、独立新增内容与研究比较对象见下文，可直接用于后续 PR。 | 提交 PR 时在正文列明源提交、文件和复用点，并保留实现摘要校验。[来源摘要](../../runtime/PROVENANCE.json) |
| 4. 根据实测决定优化 | 下文给出观测、单变量改动和复验指标，并区分无插桩服务轮与 Nsight 诊断轮。 | 每项优化带回相同 cohort 的冻结对照、时间线和请求级结果；以独立重复的变化范围决定保留哪一项。 |
| 5. 算子与融合 | 逐层路由已有 CUDA C++ 实现和绑定时自检。smooth 在相应路径执行选择、原生换入和合并，依然可能向每层 Graph 引入额外节点。Issue 允许 CUDA 或 TileLang。 | 比较相同策略、相同选集下的纯命中、少量 miss 和高 miss。先查哪些节点落在关键路径，再试把选择或合并移到换入核中；同时验证选槽、命中、写回、位级输出与 register/occupancy 变化。[路由核](../../runtime/elastic_route.cuh) |
| 6. GLM 与 DeepSeek-V3.2 的驱逐顺序 | 合并版示例写 `by_miss_rate`，缺少画像时相同的默认 miss 率会按层号排。当前分支明确使用 `by_layer_id` 作为无画像对照，要求实测排序有完整候选层数据。MiniMax 和 V4 已有分层数据。 | 在目标 GLM-5.1 量化 checkpoint、GLM-5.2 或 V3.2 上，按上下文桶累计每层 misses/lookups，先加计数再相除；冻结名单，用留出请求对比相同 T 的实测排序、层号和随机排序。目标权重下载与运行期画像分别记录。[GLM-5.1 示例](../../runtime/fixtures/elastic/glm51_quant_steady.json) · [已有 A100 画像](../../data/a100-hisparse-graph-and-c4-20261124.json) |
| 7. 可选 host 布局 | 现有方案沿用各模型的原生 host 池。CPU/NUMA 布局优化属于可选项；固定地址 VMM 解决设备页的复用。 | 如随机小搬运、跨 NUMA 读取或 PCIe 带宽成为瓶颈，先测传输方向、事务大小、并发和拓扑，再测每 rank 本地固定页、分组连续打包或拷贝合并。每次核对有效字节、物理 HBM、host RSS 与 TPOT。 |

评论中的 29.236/42.566 µs 来自 B1 强制每层 1 行/1 块 miss 的整层时长相对全驻留的增量。用 forced planning 作对照，同一实验得到 4.466/18.053 µs；无插桩 TPOT 分别为全驻留 13.159、1 行 18.464、1 块 19.052 ms。三种口径对应不同时间窗。校准时须把融合核、完整层和客户端端到端分别计时，尤其要测相邻级别间的边际开销。DSA、V4 的成本先验也需用各自的目标布局单独拟合。[作者实测与解释](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7214804961) · [模型、默认参数及实测上界](elastic-layer-offload.md)

## Issue 正文和补充评论的验收

| 要求 | 可重现实验 |
| --- | --- |
| 低压全驻留，中高压按名单逐组卸载 | 一组使用空的 `always_offload`，验证低压 level 0 的所有可切换层常驻；另一组显式指定永久卸载的 follower。未列入的层始终常驻。当前采用每个 TP 组内所有请求共享层名单的设计。分别跑持续低、中、高压和从低到高再回落的突发，记录每个 rank 的级别、实际 running batch 及队列。按请求独立选择层是另一种设计。 |
| 空间实际可用、减压回填、未覆盖的行可命中 | 用活请求占住高地址后增加压力，核对卸载前后物理 chunk 去向、逻辑上限和新请求实际得到的 KV 行；回填后核对仍存活 token。smooth 的 stale 命中要能对应到仍映射且未覆盖的行。分别报告回填峰值 H2D、最长停顿和收缩延迟。V4 的 compaction 关闭，需记录被高地址活页延迟的收缩。[内存账本](../../runtime/elastic_memory.py) · [空间复用要求](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7215166279) |
| 稳态与平滑模式、Graph、静态与动态收益 | 固定名单用 `fixed:k`；自动决策分别用 steady（按级别捕图）和 smooth（设备路由表）。在固定压力下测稳定窗口，在同一突发中测切换前后 p50/p95/p99、重捕获次数和收据。固定一个中间级和 level 0/最高级分别做 greedy 逐 token、实际 replay 检查，然后在 decode 途中各升、降一次。 |
| 单台 8×A100 的虚拟 PD | 同一批请求先 prefill，将全部必需状态和分片校验写入 SSD，停止 producer、释放其设备分配，再启动独立 decode 进程。MiniMax 同时携带主 K/V、index K 与边界 token；GLM DSA 恢复 MLA、index K/scale 和启用的压缩状态。先核对 checkpoint、分词器、请求和各 rank 对应关系，再核对续写。[原评论](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7214932485) · [MiniMax 命令与回执](virtual-pd.md) · [GLM 同 TP 导入](../../benchmarks/virtual_pd_dsa.md) |

旧 MiniMax TP4→TP8 B1 真实导入的三个请求各匹配八个 greedy token，可作接收器参照。当前分支的 B8 短波入口要求八个不同输入、64 份 rank/request 回读、每 rank 七次实际 B8 dispatch，共 56 次完成的 replay，并可用相同原生波次逐 token 对照。这个门槛只验证导入、输出与 Graph 调用；持续服务的 goodput 需要更长的独立压测。GLM-5.1 量化权重已启动下载到共享盘，本分支有同 TP 的文件导入入口和 CPU 测试，实机还需确认权重完整、两侧 KV 布局及数值结果。[MiniMax B8 驱动](../../benchmarks/virtual_pd_minimax_b8.py) · [GLM 文件接收流程](../../benchmarks/virtual_pd_dsa.md)

| 指定 checkpoint 或模型族 | 在 A100 验收的具体差异 |
| --- | --- |
| MiniMax-M3.1-Flash | 指定混合量化权重（Linear/MXFP8，MoE NVFP4）；记录 A100 投影适配和 BF16 主 KV。每个 rank 既要读对 K/V 的本地 head，还要读对复制的 index K。 |
| GLM-5、GLM-5.1 量化版、GLM-5.2-AWQ-INT4 | 三者共用 DSA 接线，分别固定权重和 tokenizer；检查实际 BF16 主 KV、lead/follow 关系、index K/scale。按运行时元数据核对共享索引组以及 follower 的搬运是否真的被前一层的计算掩盖。 |
| QuantTrio/DeepSeek-V3.2-AWQ | 作者指定 W4A16、group size 128、61 层并允许后测。可先复用 DSA 验证程序，单独收集本模型的输出、miss、带宽与尾延迟。[权重规格](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7214473098) · [优先次序](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13#issuecomment-7214848556) |
| DeepSeek-V4-Flash-60d8d707 | 已接入的是 C4 打包页的 21 个候选层，SWA、C128、indexer K 和压缩状态占用照计。BF16 C4 目标单列；验收需能从 GPU 池和传输回执读出实际每条记录的格式。 |

## 最短的同模型服务对照

1. **复用 r29 的启动结果，先补正确性与换入。** 固定权重 revision、tokenizer、TP、原生/适配引擎提交、补丁、选集粒度、实际 KV dtype 与每卡物理内存预算。给 vLLM 全驻留和 r29 Hybrid 同一批能产生自然 miss 的密封输入，分别记录实际 batch、各 rank 的 decode replay、逐 token 结果以及 Hybrid 的 miss 和实际回填。通过同模型校验后再开持续负载。
2. **先复验固定分层，再判动态增益。** MiniMax 可复用旧 B32、16–32 Ki、每请求 512 输出 token 的对照：同一提交跑 stock、冻结 T40、弹性固定同一名单，识别常驻直读及新增路由的成本。旧 PR #5 在该点为 408.35→543.87 token/s，TPOT p50 为 78.13→58.64 ms；这是冻结 T40 对原生 60 层的既有实测。再在同一请求顺序和三档到达率上加自动 steady/smooth，对比能在该预算下运行的最佳冻结级别。切换轨迹要覆盖压力回落，输出请求数及长度保持可比。[旧 B32 固定工作量结果](https://github.com/6Mikao9/request-layer-aware-hisparse/blob/299639e5da4ae824dc27d0370d637c3101e22ce2/results/a100-hisparse-profiling-20261125/issue3/b32-fixed-work/README.md)
3. **加入同模型 vLLM 两臂。** vLLM 全驻留与其 Hybrid 使用同一引擎、补丁、checkpoint、TP、请求及 Graph 模式；SGLang 内也保留全驻留与原生 HiSparse。对齐实际 HBM 和 pinned host 上限，并分别报告每个引擎的有效 KV 容量、是否达到计划 batch、TTFT、TPOT、生成吞吐和请求成功率。以同预算跨引擎最终表现评价产品目标，同时给出每个引擎相对自己全驻留的差，便于拆出引擎本身的开销。GLM-5.2 旧低压串行单 miss 实验曾从第 3 个 token 分叉，只支持诊断，不能替代同模型输出验证。CPU 模拟中的 `hybrid` 是成本模型。[vLLM Hybrid 设计](https://docs.vllm.ai/en/latest/design/hisparse/) · [模拟器与实机协议](elastic-layer-offload.md)
4. **只按事先约定的分母算 goodput。** 固定 TTFT 与 TPOT 门槛，按共同观测时长报告同时达标且成功的请求数/秒，并给出所有到达请求中的达标比例和达到目标比例时的最大到达率。排队、导入、重试与拒绝单列；顺序式 PD 另外报告 prefill、SSD 写读、导入延迟。若要比较费用，以相同计价分别核对 GPU·小时、CPU/SSD 成本和每个达标请求费用。没有价格数据时只报告资源用量。正式性能轮使用无插桩运行，同 cohort 交错 AB/BA，公开每轮结果和置信区间。[DistServe 的 SLO/goodput 定义](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 测到什么，就改什么

| 观测 | 下一次单变量试验 | 保留改动的依据 |
| --- | --- | --- |
| level 0 已落后全驻留，几乎无 miss | 查长期写穿 D2H、备份事件和常驻页表核；在相同名单与输出下做写穿开关对照，并记录首次卸载补写的代价。 | 低压 TPOT 回落，同时中压首次卸载的停顿可接受。 |
| 同 T 的校准名单与随机名单收益接近 | 用各层实际 miss 字节、带宽和 attention 消费前暴露等待重排；GLM 的 leader/follower 分开统计。 | 独立 cohort 同 batch、同 T 的稳态 TPOT/goodput 提高。 |
| smooth 纯命中仍慢、许多小核串行 | 分步开关路由与融合，以最长 rank 在同一 replay 的 select→swap→merge 依赖选择融合边界。 | 无插桩 TPOT 和关键路径均改善，原生与新路径对相同输入选出相同 K/V。 |
| 已回收 chunk 但 running batch 没有提高 | 检查逻辑上限、活页最高地址、图池/索引占用和队列需求，用额外请求验收回收空间；再调分组、分配或 compaction。 | 在同 HBM、同 host 限额下成功接收更多请求，并报告对应尾延迟。 |
| 回填时 p99 激增或反复升降 | 对齐逐 rank 切换起止和 PCIe 流量，一次仅调整回填配额、低水位驻留时间或组大小。 | 恢复低压性能的时间和突发 p99 同时可接受，goodput 维持或提高。 |
| 预测允许卸载但实测超 SLO | 按目标模型和工作点补相邻级别的端到端上界，检查 host backup、同步和排队是否被计入，重放独立到达轨迹。 | 控制器提前限流，报告 TTFT 增量、TPOT 达标率及最终 goodput 的联合变化。 |

## 2026-11-30：基线修复后的性能优化顺序

用户要求继续优化本方法、尽量接近可实现的性能上限。先完成 vLLM MiniMax 适配的地址与缓存生命周期修复，不能用每步清空 LRU 或错误读取空块的结果当作 Hybrid 基线。

以相同请求/生成工作量、TP、实际 HBM、Graph、overlap 和状态窗口为控制条件：

1. 常驻层以原生全驻留路径为参照，逐项消除额外路由、持续写穿、CPU/GPU 状态回读与图节点；不能靠丢失必要 KV 或更少计算得到更低时延。
2. 卸载层固定真实选择和换入计划，测纯管理、数据搬运及暴露等待；先回放同一计划，再验证完整 decode。沿用原生算子与工程优化算子分别保留开关。
3. 对每步全 rank 时间线构建实际依赖路径，以每层实际关键 rank 的必要字节、测得的有效带宽和可重叠区间计算下界。不可把所有核时间相加当端到端，也不可默认等待能减半。
4. 先验证稳态的可省开销，再优化切换停顿；steady/smooth、写穿、路由融合、状态回读、拷贝重叠各自消融。报告剩余差距和达到理论可省时间的比例，不承诺一定达到某个加速比。
5. 同显存下报告固定 batch 的 TPOT/吞吐，并另测能容纳的最大 batch 与 SLO 曲线；最终保留 clean 复测与对应 Nsight Systems/必要 Nsight Compute 证据。

用户补充的优化点：层已转为 offloaded、但旧 resident 物理页尚未被回收时，继续命中有效 GPU KV。现有 `ElasticMemory.plan(keep_stale=True)` 按需回收旧页；smooth/E 已由 `stale_limit`（每请求卸载时的有效 token 边界）和 `route[:,2]`（仍有物理映射的逻辑行边界）共同检查，并在 `smooth_select` 中绕过这些 KV 的 host 换入。steady/D 的 decode 路由仍直接进入原生热池，没有消费该旧驻留区；回填阶段会利用它。后续为 D 添加独立开关，优先把有效性检查融入现有地址解析，避免照搬 E 的 select/swap/merge 三段启动成本。回收、compaction、请求槽位复用必须先使对应可读范围失效，并等待先前读操作结束；不可将未映射但尚未覆盖的物理字节当作可访问 KV。MiniMax 当前 E 按 128-token 选块整块判断可直读性，部分有效块仍走热池；分别统计旧驻留命中、热池命中与真实 host miss。此项尚无新增 GPU 收益结果，不等于已解决稳态性能差距。

## 2026-11-30 用户补充的下一轮控制条件

- 机制主表按相同实际 GPU KV 字节预算对齐，主 KV、索引 KV、hot 与保留旧驻留页均计入，别名去重；host KV 上限相同。元数据、暂存、Graph/通信占用另报。不要再将相同 `gpu_memory_utilization=0.94` 当作相同 KV 容量。当前 C31 实际 14,769,192,960 B/rank，而 D/E B32 为 12,232,687,616 B/rank。**下一轮统一 B31**，先找双方能容纳同一批请求的共同预算，不能简单把 C 降到旧 D/E 池大小：当前适配共池分配单位为 3,932,160 B，初始 2,372 个索引页加最少 1,023 个 hot/尾页及一个 null 页，需要至少 3,396 块（13,353,615,360 B）；512 步末乐观下限为 3,520 块（13,841,203,200 B）。这是源码推算必要条件，不是完整原生准入保证。先核验 SGLang 能否给出与旧 C31 相同的约 14.77 GB KV 池，并实读各臂预算/峰值及舍入差额；若不足，先处理非 KV 开销，明确阻塞原因，不偷偷降低 B。保持原生自动逻辑容量，不加人为低总 token 上限。
- **已有 B32 的 E 也关闭了 `stale_hits`**，见 `minimax-tp4-marlin-indexvmm32.json` 的 D/E 配置。代码支持未回收旧页直读，不等于该功能已在这批结果中运行。下一轮 E 的 on/off 消融固定池预算、输入、层状态与生成工作量，记录真实命中与 TPOT；D 的消费端优化单独实现和验收。
- 对我们的方案和 vLLM Hybrid，收集同一稳态窗口**每一步、每层、每 rank**的有效选中 token 行、旧驻留命中、hot 命中、host miss 和实际执行搬运的逻辑字节。CPU→GPU 换入与 GPU→CPU 新 KV 备份分别累计；切换卸载/回填另列。报告总字节、每步均值/分位数、`sum(host_miss_valid_rows)/sum(selected_valid_rows)` 加权率和逐步率分布；不能只平均各层百分比。跨 TP 同时报全 rank 总量与逐层关键 rank，且最大 miss rank 不自动等于实际最慢 rank。
- MiniMax 当前 C 为 128-token 块级 hot 状态，SGLang 为 token 行级：有效 miss 与物理搬运需分开统计，将块内多搬/无效尾部、K/V 行字节、实际 head 数和去重语义明确记录。融合换入核直接读取注册 host 内存，不能靠统计 `cudaMemcpy` 次数反推出总搬运量；计划执行字节不冒充包含协议开销的 PCIe 总线硬件计数。
- 当前 lifecycle-profile 的首次满批与 dispatch 96/128 抽样仅服务正确性排错，不代表完整测窗平均 miss。后续全窗口统计独立诊断跑，clean 性能不带逐步 D2H 计数读取。
- 后续正式请求改用真实 16K–32K 输入，按 16K–24K、24K–32K 分桶，不拼接填充。当前近零 miss 异常排查先沿用原 8,409–12,191-token 的同一批 agent 请求，避免同时改变输入。原来的 12,928 是上下文容量上限，不是所有请求的实际长度。
- 已核验最近 D/E B32 没有逐步实际 miss 回执；配置中的 `profile.miss_rate` 是历史先验，不能与 C31 的两个实测快照比较。C31 首次满批每 rank 换入 18,130 个 128-token 块，96/128 近零的原因尚未确认。须在每层 Graph 内复制实际逻辑选集及换入前热池状态，再独立重算 resident/hot/miss 并核对 native swap_counts；不能在 forward 后读共享 TopK 缓冲区冒充所有层的选集。

## 2026-11-30 选集异常复核（尚未定位根因）

vLLM B31 的独立 Graph 内 pre-resolve 快照与原生 `swap_counts` 一致，但这只验证给定选集的命中分类。`selection-audit-9vngjoyb` 的 dispatch 1/96/256/450 中，抽查输入行 1、2、15、30（从 0 开始）各自的 Top-K 在 60 层上相同，在四个 TP rank 上也相同；输入行 0 则有明显层间与 rank 间差异。不能据此确认索引器有效，也不能把近零 miss 与约 37 ms TPOT 用于方法胜负表。当前优先检查索引得分退化、Graph 实际页表绑定与查询向量；不以缓存命中自洽代替模型计算正确性。

四条真实 agent 输入分别为 8,409、8,841、10,699、8,552 token，输入哈希互不相同，公共提示前缀为 1,302 token。它们来自不同代码问题与操作轨迹，不是重复输入。“相同选集”指单条请求跨层/跨 rank 相同，并非四条请求互相选集相同。原始文本、token 和选中位置保留在私有容器工作区。

`minimax4-miss31-retry-cmuvip8_` 的 SGLang D/E 诊断在第一条实际 decode 前失败：诊断包 `elastic_device` 与 `elastic_config` 不配套，触发 `KeyError: combined_peak_readback`；没有实际 miss 回执，E 未启动，失败目录保留。用户随后要求用原生 SGLang HiSparse 单独复核同一批输入的实际选集，先不做性能比较。该复核与 GLM-5.1 原生支持调查分开进行。

GLM-5.1 当前本地 A100 回执仅证明已适配的 SM80 算子可进行 Graph replay，并非未修改上游的整模 Hybrid HiSparse + Graph 验收。官方 SM80 DSA 支持 [PR #38476](https://github.com/vllm-project/vllm/pull/38476) 于本次查询仍为 open；不能将模型注册或量化权重可加载当作完整原生支持。

### 原生 SGLang 选集复测与备用基线方向

- 复测保持同一批 31 条输入、TP4、GPU 0–3、NUMA0、Top-K 16 个 128-token 块、hot 4096 和真实 CUDA Graph，在 D1/D33/D96 各保存 60 层、4 rank 的逻辑选集。vLLM 对应的 dispatch 1/33/96 回执均确认实际 B31 且 `min_d=max_d=dispatch`。这对齐了输入和采样进度，但不保证不同引擎生成的后续 token 一致；跨框架逐项选集相等需要先验证相同实际前缀与 decode 输入。
- `sgl-native-selection31-w13y8uy0` 已完成 31 个虚拟 PD 导入，在 D1 原生 forward 后的诊断导出失败：固定安装版 `Req.origin_input_ids` 为 `array.array`，不能直接 `json.dumps`。0 个有效选集 NPZ，不能据此评价模型。修正为与密封输入一致的 `list[int]` 规范哈希，包含实际容器类型的 fixture 在本机及固定 SGLang 镜像内均通过。旧源码、日志与失败输出保留；新尝试为 `sgl-native-selection31-arrayfix-8a_z5feb`。
- 用户允许：若 vLLM MiniMax 适配持续异常，按官方 Hybrid HiSparse 的机制在 SGLang 上适配 MiniMax。已整理[同框架页级 Hybrid 基线设计](sglang-hybrid-minimax-baseline-plan.md)，包括共用物理页预算、常驻/热池/host 查找顺序、备份与回收顺序、Graph/overlap、公平性和验收门槛。该文档是设计准备，尚无此新基线的实现或 GPU 结果；不能把它与官方 vLLM 实测混称。

修正后的 SGLang 复测已成功退出：31 条请求各返回 96 个新 D token，4 rank 各有 97 次完整 Graph replay（包含 overlap 的末尾前瞻），D1/D33/D96 的 60 层、4 rank 共 12 个私有快照齐全。独立从 vLLM 原始输入重算的哈希与 SGLang 31/31 相同。下表是 D1 在每个 rank 的 60 层中有多少种不同选集（忽略排序）：

| 输入序号（从 1 开始） | SGLang rank 0/1/2/3 | vLLM rank 0/1/2/3 | 两边 P 边界 token 相同 |
| --- | --- | --- | --- |
| 2 | 60 / 60 / 60 / 57 | 1 / 1 / 1 / 1 | 否 |
| 3 | 56 / 57 / 59 / 54 | 1 / 1 / 1 / 1 | 是 |
| 16 | 57 / 59 / 60 / 59 | 1 / 1 / 1 / 1 | 是 |
| 31 | 60 / 58 / 58 / 58 | 1 / 1 / 1 / 1 | 否 |

D33/D96 的 SGLang 同样有明显层间差异；vLLM 四条请求仍各自只有一种选集。不能用输入内容相同来解释此异常。两边 P 边界仅 15/31 条一致，且 P 生产者数值路径不同，因此这份证据用于定位选集退化，不是逐 token 数值等价或性能证明。vLLM D1 回执的 `graph_buckets=[]`，D2/D33/D96 为 `[31]`；不能把“配置开启 Graph”写成每个采样步都已 replay。原始位置与 token 仅留远端，公开汇总见 [选集复核](../../results/pr14-a100-20261129/minimax-selector-cross-framework-diagnostic.json)。

用户要求继续定位 selector/指针问题。下一轮诊断只新增观察：在 Top-K 将 NaN 变为统一底分之前保存实际 Q、score、索引器真实页表及 operand 布局，核对 D1 和首个完整 Graph replay。独立层缓冲避免复用 Top-K/score 导致误读；执行模式、request owner 与有效长度都须核验。进程正常退出不能替代所有 rank 的诊断回执通过。

### 数值及 Top-K 联合验收门槛（2026-11-30 更新）

用户要求后续改造或重写均保持数值正确，Top-K 也必须比较。固定 temperature=0、相同权重/输入 KV 和实际 teacher-forced 前缀；在所有计划请求、步、层、rank、head 上分别记录索引器输出及 attention 实际读取的逻辑位置。不能用物理 hot slot 比较，也不能直接把索引器快照复制成消费端证据。原始数据仅保存在私有工作区。

- 完整词表 logits 的最大绝对误差门槛暂定 `1e-3`，逐行 argmax 必须一致；同栈优先要求逐位一致。超限不得事后放宽阈值。
- Top-K 有效逻辑 ID 及顺序严格一致，核验实际有效数量、越界、重复和 padding。即使两臂同样少选也失败。额外报告 Jaccard、对称差及仅顺序变化；分数并列须另有原始分数证据，不自动豁免。
- [联合验收工具](../../benchmarks/topk_parity_gate.py)及[采集契约](../../benchmarks/topk_parity_gate.md)已有 13 项 CPU 测试通过；尚无整模 GPU 联合通过回执。历史仅 suffix 相同或选集多样性正常的结果不能替代该门槛。

`numeric-audit-jd8xkro5` 的原始得分诊断在首个实际 decode 时被采集器拒绝：同一 batch 的预热与实际请求 score/table 形状不同，触发 `snapshot geometry changed for captured indexer batch`。0 个 numeric NPZ、0 个 swap-plan 回执，退出 1，GPU 0–3 已释放。失败及旧源码保留。修复将快照按真实几何与 capture/eager 阶段分开；先做固定镜像的真实 CUDA Graph 采集器小测试，再决定整模复跑。该失败不是 selector 根因证据。

### 新研究重点：4 层共享索引预取掩盖与 `always_offload` 理论分析（2026-12-01）

针对 Issue #13 启动配置中 `always_offload` 与 `eviction_order` 的两级设计，新增基于 A100 实测数据（2026-11-24 三波逐层 miss/时延及 2026-12-01 Marlin `T0`）的定量理论分析，见 [MiniMax 四层共享索引预取理论分析](minimax-4layer-shared-index-prefetch-analysis-zh.md) 与 [聚合计算结果](../../results/minimax-fixed8-20261201/shared-index-4layer-prefetch-theory.json)：

- **核心结论**：若 MiniMax 按每 4 层共享 1 次索引组织，末尾 1 层卸载（`R-R-R-O`，15 层）在所测全部波次与 `11.231 GB/s` 拟合带宽下理论暴露传输均为 `0.00 ms`；末尾 2 层卸载（`R-R-O-O`，30 层）在绝大多数组可完全掩盖，仅少数中段高 miss 组退回 `R-R-R-O` 形成混合 `O26–O29` 即可把暴露压回 `0 ms`。在 `43.35 GiB/rank`、`L=28,672` 下，共享索引（`I60→I15`）叠加 `R-R-R-O / 混合 O26` 可将理论 $B_{\max}$ 从 `32` 提升至 `54 / 65`（`1.69× / 2.03×`）。
- **界限与待做**：本结论为模型估算且未背书共享索引对模型精度的影响；后续推进须先确认 MiniMax 4 层共享索引精度，再将 DSA 的 `skip_io` + prefetch stream 异步预取重放扩展至 MiniMax 块级缓存，并用真机 Nsight 校准 `exposed_l` 与写穿争用。

## 后续 PR 可引用的复用说明

运行时复用固定 SGLang `e7399a46` 的 HiSparse 协调器、换入及传输核、host 池、直连准入，以及 CUDA VMM 的分配、映射和访问控制。#11 提供运行时挂钩、源码摘要校验、手动钉住状态和 TP 级别同步。本实现新增按层的物理 chunk 分配策略、路由与切换、准入控制器及 steady/smooth Graph 组织。vLLM Hybrid 提供同模型比较对象；vAttention、kvcached 和 LayerKV 是虚拟显存及按层调度的研究参考。各项实现与文献可从固定来源逐一核对。[固定 SGLang 源码](https://github.com/sgl-project/sglang/tree/e7399a46f420d5903c3f2eddee74f0f9cfe68e11) · [#11 适配设计](dynamic-offload.md) · [实现来源与文献](elastic-layer-offload.md#复用的实现与相关工作)
