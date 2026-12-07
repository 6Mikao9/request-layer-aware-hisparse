# MiniMax 逐层卸载成本审计

**卸载层。** TP4 固定卸载 8 层的 Nsight 数据中，D 与原生 HiSparse B 在相同 8 层上的换入核和 sparse attention 子段耗时接近。现有证据限于这些 GPU 核和跨度。整层 decoder、完整 self-attention、等量主机搬运成本均未知。

**常驻层。** 当前实现全驻留时，整步接近关闭 HiSparse 的原生 SGLang。最强同栈数据是 Marlin B16，D/E 比 A 分别高约 0.50% / 0.13%，四臂两两完整续写 16/16 相同。各臂单轮，没有跨运行 95% CI，不能确认该幅度显著，也不能给出常驻单层开销上界。

## 卸载层与驻留层的实际核证据

在 A100 TP4、GPU 0–3 / NUMA0、同批 8 条约 8–12K 请求、相同 MiniMax checkpoint 与当时的 BF16 投影适配、Top‑K 2048、hot 4096、虚拟 P/D、完整 Graph 和 overlap 下，B 的 60 层都调用原生换入路径，D 固定 8 层。实际主 KV＋索引 B/D 各约 6.895 GB/rank，D 因粒度少 786,432 B/rank，host 主 KV 均为 6,893,076,480 B/rank。D 与 B 的整段续写未一致，也没有同窗逐层 miss 行数或实际搬运字节。

对固定 8 层（零基 0、1、2、3、15、18、47、58）与四个 rank 的 32 个同层同 rank 单元，先使用各臂 D33–64 的步中位数，再取单元中位数和配对差中位数。公开原件已按单元聚合，无法还原同一步的 B/D 配对差。单位为 µs。

| 观测 | 原生 B | 逐层 D | 配对 D−B |
| --- | ---: | ---: | ---: |
| 卸载 8 层 swap/route 核 | 42.912 | 43.328 | −0.056 |
| 卸载 8 层 sparse 主核 | 12.168 | 12.224 | +0.024 |
| 卸载 8 层主核开始→merge 结束 | 15.160 | 15.176 | +0.024 |
| 卸载 8 层 swap 开始→merge 结束 | 58.616 | 58.671 | −0.104 |
| D 常驻的另 52 层，主核开始→merge 结束 | 15.024 | 15.784 | +0.784 |

最后一行比较的是同层 B 原生 HiSparse 的计算子段，A 没有配套的完整逐层边界。整步 D33–64 统计为每步先选完整 forward 跨度最长的 rank，再在同一 rank 求核时长和，最后跨步取中位数。B/D 的跨度为 26.630/21.084 ms，swap/route 和为 4.525/0.385 ms，对应每步 60/8 次调用。核和包含重叠，跨度包含间隔。投影、index/top-k、FFN 等没有完整模块边界；merge 到下一次 merge 也可能跨相邻两层。此处没有可用的完整整层或完整 attention 时间。D34–64 的独立分类同样覆盖 60 次主 sparse attention，B/D 核和分别约 0.725/0.750 ms。均未逐类挑不同 rank 后相加。 [B 逐层](minimax-tp4-b8-profile-B.json) · [D 逐层](minimax-tp4-b8-profile-D.json) · [同 rank 分类](minimax-tp4-b8-kernel-audit.json) · [容量与输出](README.md#minimax-tp4-固定-b8-诊断)

## 整步数据随配置的变化

下表的 B8 是最慢 rank CUDA 测窗，B16/B24/B32 是共同客户端序号窗口的波次 TPOT，单位均为 ms/步。只在各行内部比较。A 关闭 HiSparse，B 为原生 HiSparse，D/E 为 steady/smooth。

| 配置与窗口 | A | B | D | E | 驻留状态和证据范围 |
| --- | ---: | ---: | ---: | ---: | --- |
| TP4 B8 BF16 投影，固定卸载，D33–288 | 19.633 | 27.360 | 20.751 | 21.748 | D/E 固定 8 层，整步诊断；D/E 与 B 续写不一致 |
| TP4 B8 BF16 投影，全驻留优化，D33–288 | 19.692 | — | 19.659 | 19.751 | 关闭逐步写回，启用融合 KV 写入，E 另启用 resident Graph；两臂与 B 参考各 8/8 相同 |
| TP4 B16 BF16 投影，D33–288 | 27.209 | 38.469 | 29.881 | 31.217 | D 含 16→24 层切换，E 固定卸载 24 层；四臂两两 16/16 相同 |
| TP4 B16 Marlin，D33–288 | 26.935 | 38.288 | 27.069 | 26.970 | D/E 全程常驻；四臂两两 16/16 相同 |
| TP4 B24 Marlin，旧索引物理池，D33–288 | 32.682 | 48.032 | 36.211 | 39.152 | D 固定卸载 24 层；E 在 D185 切换 24→32 层 |
| TP4 B24 Marlin，启用 index VMM，D33–288 | 32.682 | — | 33.214 | 32.899 | D/E 全驻留，与前行旧 A 比；各自与 A 均 0/24 相同 |
| TP4 B32 Marlin，D33–160 | — | 53.005 | 42.366 | 42.708 | 固定卸载 32 层 |
| TP4 B32 Marlin，D177–288 | — | 56.746 | 47.258 | 47.794 | 固定卸载 40 层 |

B8 优化前交错复测每臂两轮，A 19.632–19.698、D 20.442–20.458、E 21.714–21.724 ms。优化后各 arm 单轮，D/E 的 Graph 采集各 124 个 rank-step，均有 60 次融合写入与零命名缓存路由/换入核。profiled 时钟未固定，只作执行路径证据。配对消融能定位逐步写回、slow smooth 路由和非融合写入的实现开销，但 E 的单独 fast Graph 消融有输出差异。 [交错复测](minimax-tp4-b8-resident-repeat.json) · [优化消融](minimax-tp4-b8-resident-optimized.json) · [优化后核证据](minimax-tp4-b8-resident-optimized-kernels.json)

B16 Marlin 的 A/B/D/E GPU 主池加索引分别为 12,232,949,760 / 12,234,915,840 / 12,233,867,264 / 12,233,867,264 B/rank。B24 修正后的 D/E 用 12,232,687,616 B/rank，旧 A 用 12,232,949,760 B/rank。两档低压结果支持所测配置下全驻留整步接近 A，未提供 mixed 中常驻层相对 A 的逐层开销。B16 历史 BF16 与新 Marlin 同时受投影及容量变化影响。B24 的索引共享物理预算消除了提前卸载，不能把改善归因于驱逐排序。 [BF16 B16](minimax-tp4-aligned-abde-b16.json) · [Marlin B16](minimax-tp4-marlin-abde16.json) · [旧 B24](minimax-tp4-marlin-abde24.json) · [新 B24](minimax-tp4-marlin-indexvmm24.json)

B32 模型注册存储一致，GPU 主池＋索引＋未映射物理块 B/D/E 分别是 12,234,915,840 / 12,232,687,616 / 12,232,687,616 B/rank，host 主池均为 12,232,949,760 B/rank。共同排除 D161–176 后，D/E 整步约低 16–20%。两档窗口的上下文增长和 MoE 轨迹不同，不能跨档推导多卸载 8 层的边际代价。P 边界均 32/32 一致，B/D、B/E、D/E 完整续写分别仅 1/0/1 条一致。D169 生效的切换管理函数最大 rank 耗时 D 340.068 ms、E 332.018 ms，D305 扩容约 69.213 ms。关闭逐步写回意味着新卸载层需备份历史 KV，预热行数只覆盖热池。管理函数不是 GPU 独占跨度，需分别记录客户端完整窗 TPOT B 54.880 / D 46.085 / E 46.588 ms。 [B32 容量与输出](minimax-tp4-bde32.json) · [分段与切换](minimax-tp4-b32-regimes.json)

旧 TP8 B32 在 16–32 Ki、0.84 自动定容、固定 40 层的条件下，整步 TPOT p50 78.13→58.64 ms（−24.94%），两臂均有 476 个满 B32 步。其逻辑容量与批后显存存在差异，实际 KV 字节和 overlap 证据不足以把它视作当前 TP4 动态实验的重复。旧 TP8 B8 的 32–64 Ki trace 窗口各自独立选取，也只提供机制方向。 [TP8 B32 原件](https://github.com/6Mikao9/request-layer-aware-hisparse/blob/299639e5da4ae824dc27d0370d637c3101e22ce2/results/a100-hisparse-profiling-20261125/issue3/b32-fixed-work/README.md) · [TP8 B8 时间线](https://github.com/6Mikao9/request-layer-aware-hisparse/blob/299639e5da4ae824dc27d0370d637c3101e22ce2/results/a100-hisparse-profiling-20261125/issue3/nsys-real-b8/README.md)

## 还缺的证据

严格的逐层结论需要同模型权重、同投影和量化、同输入和继续生成轨迹、同实际 B、TP、NUMA、时钟、Graph/overlap 和实配主 KV、索引及 host 字节。对同 rank、同层、同目标 D 步保留完整 decoder 和 self-attention 的 GPU 执行边界，同时记录实际选择数、miss 行数、合法搬运字节及时间线。用独立 clean 重复量化运行间波动，用 profiled twin 检查插桩成本和稳态/切换边界。A/B/D/E 之外的 vLLM C 近零 miss 跑次已排除。当前跨引擎选集审计也只提供异常线索，31 条中仅 15 条的 P 边界一致，不能默认所有请求拥有相同生成前缀并作逐项等价比较。第 3 和第 16 条的 D1 边界一致，可优先定位，仍需核验两个生产端的数值路径。
