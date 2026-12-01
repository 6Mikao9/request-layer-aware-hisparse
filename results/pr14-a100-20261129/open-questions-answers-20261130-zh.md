# MiniMax 性能与 PR #14 待统一回复

> **历史归档（2026-11-30，TP4）。** 下文保留当时的目标、问题及读数。后续 TP8 自动 D 在约 25–29K 上下文、B32 时约为 34.21 ms/步，实际始终为 T0 全驻留，因而未触发选层。此类对照已按用户要求停止。当前实验比较全驻留 A、自动 D、随机 R 在同一计划到达率下的稳态解码吞吐。 [TP8 B32 聚合](minimax-tp8-long-b32-auto-clean-20261130.json) · [当前开放环实验与优化](../../docs/implementation/minimax-open-loop-virtual-pd-zh.md)

当前优化目标是 SGLang 逐层版 D 在现有 MiniMax TP4 满 B32 两段稳态窗口都达到 **低于 40 ms/步**。现有读数为 42.3656 和 47.2579 ms/步，分别还需降低超过 **2.3656 ms（5.58%）和 7.2579 ms（15.36%）**。保持冻结输入、实际 B、TP、同栈投影及量化、Top-K、hot、实配预算、Graph 与 overlap。E 另列，切换不混入稳态。历史数据保留为诊断，温度 0 的联合正确性门槛通过后再列正式性能。 [B32 分段回执](minimax-tp4-b32-regimes.json) · [联合门槛](../../benchmarks/topk_parity_gate.md)

## 1. 卸载层比原生 HiSparse 慢多少？

固定 TP4 B8 的同 8 层、同 rank Nsight 汇总中，B/D 的换入核中位数为 **42.912 / 43.328 µs**，swap 开始到 attention merge 结束为 **58.616 / 58.671 µs**。两个观测子段接近。整步换入核和为 **4.525 / 0.385 ms**，对应 60/8 次调用，不能用它判断单层搬运效率。现有公开 trace 没有完整 decoder/self-attention 边界，也没有相同实际 miss 和有效搬运字节的证明；B8 的完整续写未对齐。 [同层配对审计](method-layer-overhead-audit-zh.md)

## 2. 驻留层能否接近关闭 HiSparse 的原生 SGLang？

**全驻留整步已接近。** 同栈 Marlin B16 的 A/D/E 为 **26.9347 / 27.0685 / 26.9702 ms**，四臂两两完整续写 16/16 一致。D/E 较 A 增 **0.50% / 0.13%**，各单轮，无法判断差距是否显著。优化后的 B8 D/E 都观测到 60 次融合写入、零命名路由或换入核。B24 启用索引物理池共享后保持全驻留，较旧同批 A 增 **1.63% / 0.66%**，续写有差异。仍缺 mixed 状态下常驻单层与 A 的严格模块边界，以及温度 0 的全 logits/Top-K 对照。 [B16 实测](minimax-tp4-marlin-abde16.json) · [B8 核证据](minimax-tp4-b8-resident-optimized-kernels.json) · [B24 复验](minimax-tp4-marlin-indexvmm24.json)

## 3. 为什么旧 C31 看起来比 C24 和 A24 快，C32 怎样？

同版本 C24→C31→C24 为 **33.1431→23.1740→33.0214 ms**，C31 有 28/31 请求在测窗只重复一个普通 token。旧适配把真实空块 `0` 错传为 `128`，实际 CUDA 和 Graph 测试均重现错误；修复后塌缩消失。随后又发现热缓存随 decode 重置；修复后 B31 **37.2726 ms** 仍有跨层选集退化，近零 miss 不能作为性能参照。原生 SGLang 对同输入的 D1 抽查，每 rank 60 层有 **54–60** 种选集，vLLM 为 1 种。31 条仅 15 条 P 边界一致，第 3 和第 16 条可优先定位，仍需核验两套生产端的数值路径。当前源码审查还定位到 fused writer 用连续 `slot * 128` 写索引，未计 HMA 页 stride；独立回归脚本已备，需以修复后的联合数值回执和同负载 clean 复跑重新建立基线。C32 停在 31/32 已导入、零 decode 的接入屏障，无法据此定原生容量上限。 [空块审计](minimax-null-block-audit-zh.md) · [热状态诊断](minimax-lifecycle-fix-diagnostic.json) · [选集复核](minimax-selector-cross-framework-diagnostic.json) · [stride 门槛](../../benchmarks/vllm_minimax_index_stride_gate.py) · [C32 接入](minimax-tp4-c32-admission-failure.json)

## 4. 已卸载层的旧 resident 页尚未复用，能否继续命中？

**E 已有可读旧页命中路径，但这批 B32 明确关闭了 `stale_hits`。D 当前 decode 路由没有使用它。** E 要同时通过请求卸载时的有效 token 上界 `stale_limit` 与仍映射的逻辑行上界 `route[:,2]`，MiniMax 以整 128-token 选块判定。D 的回填可以利用旧页，正常 decode 仍走原生热池。已撤销映射的行即使旧字节在物理内存还未覆盖，也不能读。候选优化需确保回收、压紧、覆盖和请求槽复用先使旧状态失效，且读写顺序安全。缺少 E 启用该开关的同配额收益，以及 D 加入这条路径后的真实命中、联合正确性与 clean 稳态回执。 [旧页命中审计](../../docs/implementation/issue13-pr14-audit-zh.md) · [B32 配置](minimax-tp4-marlin-indexvmm32.json) · [路由实现](../../runtime/elastic_device.py) · [物理映射账本](../../runtime/elastic_memory.py)

## 5. 当前实际 miss 和搬运量能否比较？

**还不能比较同窗口的真实搬运量。** D/E B32 无逐步实际 miss 回执，策略里的 `profile.miss_rate` 是先验。历史 C31 每 rank 首个满批观测到 **18,130 个 128-token 块**换入，后续少量采样近零；独立检查能从异常逻辑选集重算出相同 miss，不证明选集或工作量正确。B/D B8 的核时长和调用数也不能还原 payload。需要在相同 teacher 前缀、Graph/rank/层/步上分别记录常驻命中、热命中、主机 miss、实际有效行和字节，并把 H2D 换入、D2H 写回、切换整历史备份和 GPU DRAM 计数分开。 [实际 miss 缺口](../../docs/implementation/issue13-pr14-audit-zh.md) · [B8 分类计时](minimax-tp4-b8-kernel-audit.json)

## 6. 为什么实配预算和切换点不同？

同一 `0.94` 比例之下，启动后权重、通信组、Graph 等实占不同。早期 SGLang BF16 展开投影与 vLLM Marlin 的注册模型存储差约 **2.46 GiB/rank**；SGLang 接同类 Marlin 后差缩至约 **44.24 MiB**，残余 KV 池差仍存在。复用五个单成员 NCCL 组实测每 rank 省 **2 GiB**，E10 从 D225 进入 mixed 变为整波 level 0。索引物理池共享修正让 B24 在物理预算未增加时恢复全驻留。B32 实配 GPU KV B/D/E 为 **12,234,915,840 / 12,232,687,616 / 12,232,687,616 B/rank**，共同 host **12,232,949,760 B/rank**。D/E 从 32 层在 D169 生效切到 40 层；管理函数最大 rank 为 **340.068 / 332.018 ms**。本轮未启用逐步写回，新卸载层需备份旧历史。切换与容量增长另计。 [显存对齐](framework-alignment-zh.md) · [通信组复验](minimax-tp4-singleton-nccl-e10.json) · [B32 分段](minimax-tp4-b32-regimes.json)

## 7. 共享池关键链若缩短 10%，能换来多少 decode 收益？

**暂无实机整步换算值。** 若某段在相同 dispatch 中对关键路径暴露的时长为 $X$，只把该段缩短 10%、其余依赖和开销不变，理想净节省至多约 $0.1X$。例如只缩短 B8 D 的 0.385 ms 命名换入工作之和，完全串行暴露的宽松估算也只有 **0.0385 ms/步**，不能外推到 B32。若原估算的 10% 指整个 decode 关键路径，仍需先证明依赖和真实跨度。旧共享 LRU 的 B48 TP8 等热槽对照中，isolated/shared Graph 为 **100.821/135.490 ms**，零 miss 单核 GPU DRAM 读为 **2.81/190.80 MB**，说明现有全池扫描管理可抵消潜在收益。这里的共享 LRU 与已上线的 index VMM 物理池共享不同。需要对同样 hit、victim、payload 和物理预算的候选，采集依赖可核验的 Nsight 时间线及重复 clean 整步。 [B48 与零 miss 对照](../a100-hisparse-profiling-20261125/README.md) · [扫描开销](../../docs/implementation/shared-lru-scan-microbenchmark.md)

## 8. 原 PR 完成到哪里？

原 #14 已实现压力控制、分层、steady/smooth Graph 路由和 PD decode 准入。后续固定镜像完成单卡 VMM/搬运门槛、MiniMax 同 TP4 文件导入、全驻留优化、B32 自动正向切级与整模 Graph/overlap。B32 两段固定状态窗口的 TPOT 比 B 低 **约 16–20%**，属于单轮整步诊断。以下仍待验收：温度 0 同前缀全词表 logits 和有序 Top-K、回填及回收后活页正确性、真实压力反复变化、层级成本归因、三档持续并发/SLO goodput、正式跨引擎基线。自动压力测试关闭了未校准的 SLO，不能以该结果验收 SLO 算法。 [PR / Issue 验收矩阵](../../docs/implementation/issue13-pr14-audit-zh.md) · [B32 整模回执](minimax-tp4-bde32.json)

## 9. 三模型、虚拟 PD 和 CUDA Graph 的实际状态

- **MiniMax。** SGLang 同 TP4 虚拟 P→D 已有真实 A/B/D/E Graph 和 overlap 证据，B32 B/D/E 仍缺联合正确性。vLLM C 有 A100 接入、模型运行与 Graph 诊断证据，索引正确性未验收。受上游 A100 支持限制，备用 SGLang page-resident Hybrid 已有设计，暂无该设计的运行结果。 [MiniMax 实机](README.md) · [备用基线设计](../../docs/implementation/sglang-hybrid-minimax-baseline-plan.md)
- **GLM‑5.1。** A100 上已适配 BF16 split-KV 消费端与 SM80 索引，并有更换物理槽或多次 Graph replay 的算子回执。最近可核对的 checkpoint 记录为 **61/81** 分片校验，当前齐套未知。暂无整模 P→D 和 Graph 数值验收；准备的端点依赖 SM80 适配。 [算子回执](vllm-sm80-consumers.json) · [权重记录](README.md) · [GLM 接线](../../benchmarks/virtual_pd_dsa.md)
- **DeepSeek‑V4‑Flash。** 原版权重已在 TP8 加载，单请求文件 P→resident D 完成，512 个新 D 步中 **511** 为 Graph，丢掉前 32 步后 **480/480** 为 Graph，导入读回通过；第 **7** 个 D token 首次分歧。该结果未覆盖多请求 Hybrid、配对性能或全 BF16 C4，原生打包 C4 有独立算子门槛。DeepSeek‑V3.2 仅有 SGLang DSA 接线准备，不能用 V4 回执替代。 [V4 整模进度](README.md) · [C4 门槛](v4-c4-sm80-gate.json) · [三模型正式计划](../../benchmarks/pr14_three_model_pd_zh.md)
