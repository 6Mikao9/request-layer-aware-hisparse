# 全驻留时的额外开销与快速路径

全驻留的 per-layer HiSparse 应直接使用逻辑位置上的 GPU KV。模型本身的索引器和稀疏 Top-K 计算与全驻留基线一样保留；可消除的是热槽选择、LRU、换入以及纯为未来卸载准备的逐步写回。零 miss 不是这些工作的零开销证明。

## 独立开关

- `features.write_through=false`：已有功能。驻留层不再每步写回 host，真正卸载前由 `flush_newest` 从第 0 行补齐完整历史，然后才能回收驻留区。卸载层仍持续备份。保持请求水位和 host 槽预留；首次卸载的全量 D2H 单独报告，不能称其无代价。
- `features.resident_fastpath=true`：本次新增，默认关闭，目前仅验证 MiniMax smooth 接口。启动前捕获 generic/resident 两组完整 Graph；全驻留时直接读写 resident 视图，跳过 store-route、select、stock swap 和 merge。存在卸载层或尚未完成的 backfill 时使用 generic Graph。始终卸载的层非空时不启用该快速路径。
- `features.resident_fused_store=true`：本次新增，默认关闭，仅 MiniMax。复用固定 SGLang `e7399a46` 的 `sglang/kernels/ops/kvcache/minimax_store_kv_index` 原生融合写入核，目标主 KV 改为 resident 视图。原生 `_enable_hisparse` 会全局禁用该融合，导致未卸载的层也退回主 KV 和索引分别写入。该开关只在驻留、单位 scale、兼容 dtype/NHD、逻辑地址以及原生融合谓词均满足时启用；mixed smooth 和 offloaded 路径回退。它是与全驻留基线对齐的工程优化，独立消融，不归为选层算法收益。

Graph key、读视图、写入地址和换入旁路共用同一个判断。回填完成并同步后才能切回 resident。捕获只允许启动时执行一次，已有请求或回填任务时拒绝收缩 backing。两组 Graph 保留相同的 VMM 地址、hot-base anchors 和容量计费；新增 Graph 输出及元数据的实际显存需在 GPU 上记录。

## 验证与边界

2026-11-29：本机配置、路由、写回、设备状态及配对策略测试 49 passed、1 skipped、32 subtests passed。新增路由测试覆盖全驻留时三个热池路径不被调用、混合状态恢复通用路径、capture 异常后恢复 backing、拒绝运行中重新捕获。CPU 通过不代表模型 GPU 性能通过。

单卡 CUDA 验证覆盖 write-through 开关下的逐字节 K/V、强制 host warm、VMM 重新映射和 resident/generic Graph 切换。模型消融复用同一 TP4 B8 封存输入，GPU 0–3、NUMA0，完整 Graph 和 overlap，预热 32 步后测 256 步。下表以最慢 rank 的 CUDA 窗口计时。

| 路径 | 写回 | 驻留 Graph | 融合写入 | ms/步 | 与 B 后缀一致 |
| --- | --- | --- | --- | ---: | ---: |
| A 原生全驻留交错复测 | 不适用 | 原生 | 原生 | 19.63203–19.69826 | 8/8 |
| D | 关 | steady | 关 | 19.99066 | 8/8 |
| E | 开 | 开 | 关 | 20.44621 | 0/8 |
| E | 关 | 开 | 关 | 20.02561 | 8/8 |
| D | 关 | steady | 开 | 19.65855 | 8/8 |
| E | 关 | 开 | 开 | 19.75058 | 8/8 |

只启用 E 驻留 Graph 的跑次出现后缀分歧，暂作诊断。E 关闭写回后的组合以及开启融合写入的 D/E 与 B 的 8 条续写一致，独立原生参考仍待验收。D/E 融合版 Nsight 均已采集，在各自 124 个 rank-step 中，每步每 rank 均记录 60 次原生 `store_kv_index`、0 次缓存路由或换入核。D 采样 SM 时钟为 1155–1410 MHz，E 未通过固定 SM 时钟核验。这两份 profile 仅用于确认执行路径，耗时比较沿用上表的 clean 窗口。[融合版核路径回执](../../results/pr14-a100-20261129/minimax-tp4-b8-resident-optimized-kernels.json) · [实机消融汇总](../../results/pr14-a100-20261129/minimax-tp4-b8-resident-optimized.json) · [A 交错复测](../../results/pr14-a100-20261129/minimax-tp4-b8-resident-repeat.json)

下一步在固定有序输入的嵌套批量中寻找 C、D、E 首次实际 mixed 的 B。C 使用原生自动放置，D/E 从 level 0 随容量压力自动切级，关闭 SLO 准入且不强制卸载。用完整的 rank 证据核对导入、首个 D 步和稳态，并要求全驻留与 mixed 发生在相邻的已完成批量。B8 的低压观测只评估全驻留路径，首次 mixed 边界和切换收益待测。
