# MiniMax TP4 · vLLM Hybrid 空块哨兵诊断

旧版 C 的 A100 适配层把 `resident_null_block` 传成页大小 128，实际空块编号为 0。真实 CUDA 测试复现了两种地址错误：已驱逐页读取 GPU 空块 0，真实驻留块 128 被当作未驻留而触发换入。旧 C 结果保留作诊断，退出性能比较。该结论限于本次固定的适配调用路径。 [公开证据](minimax-c31-null-block-evidence.json)

![旧版 C 的 TPOT、CUDA 核分类和地址路由](minimax-null-block-audit.png)

## 旧版复测与输出异常

| 同冻结代码顺序 | Clean 客户端 TPOT（ms/步） |
| --- | ---: |
| C24a，第一次 B24 | 33.1431 |
| C31，B31 | 23.1740 |
| C24b，第二次 B24 | 33.0214 |

C31 有 28/31 条请求在 D33–288 内反复输出同一个普通 token。两次 C24 结果接近，C31 较低的 TPOT 伴随负载退化。这组三次复测只用于定位异常。

## CUDA 路由与导入内容验证

| 驻留表条目 | 旧参数 128 | 修正参数 0 |
| --- | --- | --- |
| 0，空块 | 直接读 GPU 块 0，取到错误内容 | 从 host 换入 hot 缓冲区，再读取 |
| 128，真实驻留块 | 被判为缺页，从 host 换入 | 直接读 GPU 块 128 |
| 127，真实驻留块 | 直接读 GPU 块 127 | 直接读 GPU 块 127 |

单算子测试交叉覆盖两种哨兵、eager 和 CUDA Graph、128 行和 1 行逻辑块，共 8 项，每行 512 B。旧参数 4 项复现错误地址，修正参数 4 项通过地址和 KV 内容核对。两种参数都表现为首次 gather 1 块、重复选择 gather 0 块，说明只看换入计数无法发现这次路由错误。测试也核对了无效选择和 Graph padding 的掩码。

独立的 host 内容审计覆盖首个 D 步前已捕获的导入槽，31 请求 × 60 层 × 4 rank，变化字节数为 0。该审计验证了这一范围内导入后的 host 内容，CUDA 路由测试另行验证了消费端读取。 [地址测试与 host 审计原始聚合](minimax-c31-null-block-evidence.json)

## 旧版 Nsight 观测

| 观测项（ms/步） | C24 | C31 |
| --- | ---: | ---: |
| Graph span | 31.201 | 36.111 |
| MoE expert GEMM | 17.263 | 7.092 |
| KV resolve + gather | 0.382 | 14.149 |
| Index score + TopK | 3.404 | 4.177 |
| 其他 GEMM 与归约 | 6.995 | 6.707 |
| 主稀疏 attention | 1.604 | 1.537 |
| Attention merge | 0.362 | 0.414 |
| 已命名 TP collective | 2.302 | 2.723 |
| 其余核 | 3.558 | 3.379 |

聚合包含 C24 的 33 个和 C31 的 31 个满批 dispatch。C31 的采集直方图另有 8 条 B6 rank-step 记录。Graph span 是单独的 elapsed 指标，其他行是按核名分类后的耗时和，可能互相重叠，也仅覆盖对应类别的核。Nsight 与 clean TPOT 来自不同采集。C24 和 C31 的 MoE expert GEMM 数均为每个满批 rank-step 114 次，resolve + gather 均为 120 次。MoE 核耗时由 17.263 降至 7.092 ms 的观测出现在异常输出负载下，无法据此量化哨兵错误对 MoE 或整步耗时的因果贡献。 [Nsight 公开聚合](minimax-c31-null-block-evidence.json)

## 修正后整模

修正后的 B31 已完成 124 次导入核验及 31×512 个新 token。D32→D288 的 clean TPOT 为 **129.8931 ms/步**，D33–288 的单 token 重复请求由旧版 28/31 变为 **0/31**，每请求不同 token 数为最少 12、中位 66、最多 151。四 rank 各有 503 个满 B31 Graph 步和 1 个首次 eager 步；另有原生部分批次调度。

同版 B24 对照也完成，clean TPOT 为 **47.5650 ms/步**，单 token 重复请求 0/24。以上是修复地址错误后的诊断，**不是合格的跨框架胜负结论**：独立同后端原生续写仍未通过，且后续发现热状态生命周期存在错误，见下文。

匹配 B31 的 Nsight 已完成。每步选 Graph span 最长的 rank，再取 31 个满批步骤的中位数：Graph 128.691 ms，resolve + gather 核时间和 94.928 ms，MoE expert GEMM 18.401 ms。命名核时间可能重叠，不是可直接相加的关键路径分解。[聚合结果](minimax-gather-adaptation-diagnostic.json)

[下载 PDF 图](minimax-null-block-audit.pdf)

## 原生实现对照与搬运适配

官方固定树 e8ef1e07 的 [resolver](https://github.com/neuralmagic/vllm/blob/e8ef1e07bd2f174bebfe34c3a3e35e952931efb1/vllm/v1/hisparse/runtime.py#L889-L927) 最后一参为 0；[compact gather](https://github.com/neuralmagic/vllm/blob/e8ef1e07bd2f174bebfe34c3a3e35e952931efb1/csrc/libtorch_stable/hisparse_kernels.cu#L640-L674) 以一个 warp 搬一条 token 行。本地 MiniMax 以 128 行为选择/LRU 逻辑块，却把这 128 行放进同一个 warp 的串行循环，未相应调整块内搬运并行。新实验候选保留同一 compact plan、同一 CUDA grid 和向量读取，只把 (miss block, row offset) 分给 warp。它尚未接入整模，须先完成逐字节 Graph 正确性和单核对照。不能将一个块当作 512 B：本模型每个完整 miss 块名义载荷为 128×512=65,536 B。

独立 A100 CUDA Graph 测试已通过候选地址/字节正确性门槛。合成 pinned host 工作集至少 96 MiB，B31 每请求缺 1 块时原适配 gather 为 240.302 µs、行并行候选为 84.070 µs；缺 4/8/16 块时两者均接近 25 GB/s，差异很小。这是单 GPU 合成搬运实验，不能当模型加速。另一个 torch.compile 窄别名测试首先在原生路径触发 synthetic-base 尺寸错误，失败已保留。改用覆盖完整 backing 的别名后，原生和候选的 16 项 eager/Graph 测试及两项 fullgraph 编译测试通过；两端峰值额外分配均仅 1,024 B，未出现整份 KV 克隆。候选尚未用于整模型。

## 第二个适配问题：decode 反复清空热状态

固定适配的 connector 对每个 scheduled request 都构造 `row_mirrors`，包含正常 decode；worker 却以此字典非空为条件，对全部请求、全部层调用 `reset_request_state_indices`。字典即使各值为空也为真。因此只修正空块编号后的 129.893 ms 仍不是合格的 Hybrid 基线。

官方固定树的 [worker](https://github.com/neuralmagic/vllm/blob/e8ef1e07bd2f174bebfe34c3a3e35e952931efb1/vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py#L360-L432) 依靠请求映射刷新和回收 host block 的失效，并未以 row mirror 触发整行清空。新补丁将本地额外 reset 限定为 scheduler 的新请求/重启请求和显式恢复请求，只清对应持久槽位；持续 decode、后续 prefill chunk 和重排保留热状态。首次尚无映射时暂存 reset 意图，完成请求清理暂存项。原有 host block 回收和写入失效保留。

本机 8 项 CPU 回归通过；固定镜像 5 项源码/所有权检查及 4 项生命周期/空块测试通过。新的 B31 clean 已完成，**保留原 gather，不与行并行优化捆绑**：客户端波次 TPOT 为 **37.2726 ms/步**，名义窗口吞吐为 831.711 token/s。124 次导入读回通过；每请求 512 个新 D token，四 rank 均有 503 个满 B31 Graph 步和一个首次 eager 步，另有 16 个部分批次步骤。

该数字仍不进入正式胜负表。D33–288 没有单 token 塌缩，但相对上一轮“每步清热状态”的输出，只有 2/31 条完整后缀相同，其余从不同位置分叉，不能直接归因为数值误差；独立同后端原生续写也未验收。当前正在追加实际 selected hot KV 与 host 的逐字节抽查，以及同窗 Nsight 核分解。[clean、输出控制及编译门槛回执](minimax-lifecycle-fix-diagnostic.json)

用户提出 B24 全驻留约 33 ms、B31 Hybrid 约 37 ms 是否异常。两者跨框架且实际 B、驻留状态和 KV 预算不同，不能据此认定不可能，也不能据此判定我们的 B32 逐层实现已输。须补齐以下证据：同一 vLLM 修复版的 B24/B31；真实满批、换入块和所读 KV 内容；MoE/投影、attention、通信与 KV 路径分项；同 B、同预算的 D/E 对照。旧 C24 的 33 ms 已撤回，不应与 SGLang A24 的全驻留 32.6817 ms 混淆。

## 生命周期修复后的 Nsight 与选中热槽抽查

`lifecycle-profile-v3` 正常结束。此前第一次缺少 CLI 模块、第二次入口未接入采集钩子，分别保留失败与未产生 Nsight 的记录。新冻结包核验实际入口的 native capture 和 swap audit 调用，固定镜像 15 项 CPU 测试通过后再启动；读取用的每步镜像元数据在原生清理前保留引用，仅诊断路径生效。

dispatch 96–128 中取 31 个满 B31 步，每步选择完整 Graph 最长的 rank，跨步中位数如下：

| 项目 | ms |
| --- | ---: |
| 完整 Graph span | 36.3100 |
| resolve + gather 核时间和 | 1.1900 |
| 其中 resolve | 0.8558 |
| 其中 gather | 0.3363 |
| MoE expert GEMM 核时间和 | 19.4103 |
| 其它 GEMM/归约核时间和 | 7.2093 |
| index score/TopK 核时间和 | 4.2052 |
| 主 sparse attention 核时间和 | 1.9297 |
| attention merge 核时间和 | 0.4297 |
| 命名 TP collective 核时间和 | 3.0141 |

核时间可能重叠，分类和不能当作可相加的端到端贡献；resolve 和 gather 的中位数之和也不要求等于两者合计的中位数。修正前每步误清缓存的 Graph 为 128.691 ms、resolve+gather 为 94.928 ms，MoE 为 18.401 ms。新轮的 MoE 没有异常降低，主要观测变化在 KV 路径。

首次满批及 dispatch 96/128，共 12 份 rank 回执 × 60 层，对选中 hot 块的偏移 0/31/63/127 进行抽查，屏蔽当前未写满尾部。合计比较 **430,325,760 B，差异 0 B**。这是所选行的内容一致性证据，不是全 KV、全步、indexer 选集或完整输出验收。第 96 步四 rank 的换入计划均为 0 块；第 128 步 rank 0/1/2 各 1 块，rank 3 为 0，每 rank 选中 29,760 块。这两处不能作为完整测窗的平均 miss 率。部分 hot lease 的零项计数只是额外保守观测，不应在未核对全驻留请求的按需分配前认定非法访问。

下一轮按用户最新要求统一 **B31、相同实际 GPU KV 字节预算**，补齐全窗口搬运/miss 计数及 E 的 `stale_hits` 开关。已准备但未启动的 B24 复测取消；上文 B24/B31 扫描不再作为下一步优先任务。
