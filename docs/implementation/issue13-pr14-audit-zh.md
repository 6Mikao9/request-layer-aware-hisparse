# Issue #13 逐层 HiSparse 验收与优化指南

核查基线为 2026-11-28 合并的 #14，提交 `c0dcb765`。PR 实现了压力控制、全局分层、两种 Graph 路由和 PD decode 准入。当前分支另加了 SLO 校准保护、明确的逐层排序来源和顺序式虚拟 PD 验证入口。要回答部署问题，仍需在同一模型、相同物理预算和相同请求轨迹上测出哪些压力点适合固定分层，哪些压力变化足以抵消动态切换的开销。[Issue 正文](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/13) · [原 PR](https://github.com/6Mikao9/request-layer-aware-hisparse/pull/14)

## 11 月 29 日核实的实机与源码结果

| 运行范围 | 已观察到的结果 | 仍待测量 |
| --- | --- | --- |
| vLLM `0.29.0+hisparse` 的本机 r29 适配，MiniMax-M3.1-Flash，8×A100 TP8 | K/V 实际为 BF16。HMA 日志记录了 host 和 hot 池创建，八个 rank 均完成 Graph capture。`/v1/chat/completions` 返回 HTTP 200，201 个输入 token 生成了 4 个输出 token。 | 此次设置为 hot 4096、`max_num_seqs=1`、`capture_sizes=[1]`。这条短请求可以验收服务启动及生成；自然 miss、实际回填字节、较高并发下的 Graph replay、与同版本全驻留的输出一致性和 SLO goodput 都需有各自的回执。 |
| SGLang 弹性组件，单张 A100 | `runtime.cuda_elastic_gate` 的 VMM、路由核和搬运三组检查全部通过，VMM 使用了 FABRIC 回退路径。覆盖的搬运含 token 行和原生打包 C4 记录。[门禁实现](../../runtime/cuda_elastic_gate.py) | TP8 模型服务中的跨 rank 切级、PD 导入后的正确输出、真实压力下的容量复用和性能。V4 全 BF16 C4 仍是独立实现项。 |
| 固定源码与本地 CPU 回归 | 固定源文件校验 58/58 项匹配。该轮本地 CPU 套件报告 371 项，另记 4 项因 clang 条件跳过。[固定来源](../../runtime/PROVENANCE.json) | CPU 覆盖与单卡门禁均不提供模型服务延迟、吞吐或跨引擎性能差值。 |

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

## 后续 PR 可引用的复用说明

运行时复用固定 SGLang `e7399a46` 的 HiSparse 协调器、换入及传输核、host 池、直连准入，以及 CUDA VMM 的分配、映射和访问控制。#11 提供运行时挂钩、源码摘要校验、手动钉住状态和 TP 级别同步。本实现新增按层的物理 chunk 分配策略、路由与切换、准入控制器及 steady/smooth Graph 组织。vLLM Hybrid 提供同模型比较对象；vAttention、kvcached 和 LayerKV 是虚拟显存及按层调度的研究参考。各项实现与文献可从固定来源逐一核对。[固定 SGLang 源码](https://github.com/sgl-project/sglang/tree/e7399a46f420d5903c3f2eddee74f0f9cfe68e11) · [#11 适配设计](dynamic-offload.md) · [实现来源与文献](elastic-layer-offload.md#复用的实现与相关工作)
