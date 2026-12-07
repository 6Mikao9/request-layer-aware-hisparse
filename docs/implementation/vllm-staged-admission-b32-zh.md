# vLLM C32 文件 PD 准入诊断

C32 在 31/32 条请求完成四 rank 导入验证后停滞，尚未 dispatch D。严格全波次屏障保留已验证请求的 KV 和原生预留。现有回执足以重建一个可能的增量缺口，最终分配器状态仍待采集。C31 是较低并发的备用对照，C32 此次未测得原生容量边界。单独修复 C31 的 prompt 尾页观测器不会改变这条准入路径。

## 预留和回收如何相互影响

- 远程导入在原生 scheduler 中进入 `_inflight_prefills`。四 rank 验证后，文件 PD 接入器发布原生接收完成，但全波次屏障继续阻止该请求进入 decode。原生完成回调不删除该集合成员，首次调度完成 prefill 后才删除。最后一条导入因此可能仍需满足前 31 条的剩余预留。
- 驱逐完成会标记 `hot_required`，hot 块由下一次正常调度分配。原来 resident 页的空槽仍占页表位置，remaining-block 估算不会要求全部补回这些历史页。尚未分配的 hot 块进入设备预留。回收的 `has_hot` 只识别实际分配，继续回收时可能再次以完整 hot 成本判断是否值得回收。
- 已导入 31 条的回执重建出 2372 个 index 页和 303 个剩余 resident-origin 页。若 5 条 host import 已各占 32 个 hot 块和一个尾页，再计一个空块，GPU 池约有 915 块空闲。若另 26 条均未分配 hot，却各预留 32 块，第 32 条前可用约 83 块，低于 host fallback 所需约 100 块。这个推导依赖分配状态，待终止诊断确认实际 free、预留、hot required/allocated 和可回收页。整池 3756 块仍高于全量 host 路径的静态下界 3496 块。

固定 r29 源码位置。Scheduler 的 reservation 和入集合在 `vllm/v1/core/sched/scheduler.py:1110–1143,1185–1200`，正常调度移除 prefill 预留在 `:1501–1516`，预留计算和接收完成在 `:2847–2890,2892–2940`。Hot 与 resident 估算在 `vllm/v1/core/single_type_kv_cache_manager.py:882–920,953–988`。驱逐后延迟分配在 `vllm/v1/core/hisparse_coordinator.py:827–835`，继续驱逐的成本判断在 `:433–481`。源码摘录位于本地 `inspection/framework-alignment-sources-20261130`。

## 候选实验

暂未实现 phased intake。候选是通过正常 scheduler 让已完成四 rank 验证的请求先执行一次真实 D。该步必须走原生 `allocate_slots`、block-table 更新、worker 初始化和输出回执。首次 dispatch 后可用原生 `next_decode_eligible_step` 的 eligibility 检查临时挡住第二步，确认 PP1 中没有其他路径同时拥有该字段，并在全波次通过后恢复。D1 保留在每请求的输出和序号证据中，统一测窗仍按各请求 D32→D288。若采用无第二步屏障的正常异步方案，应另标为 phased/native intake。两种实验都要与原全波次启动结果区分。

禁止直接调用 `activate_hot`、伪造新 token 或外部导入 token，以及删除原生 reserved。前者直接调用 `get_new_blocks`，跳过容量检查和 SchedulerOutput 发布。保留原生 checkpoint/source pins 和阻止未验证页参与回收的保护。单纯将预留块变成实际 hot 块不会提高 `free - reserved`，只有随后通过原生回收真正释放剩余页，才可能帮助第 32 条。

源码定位。原生 RUNNING eligibility 切点见 `sched/scheduler.py:568–595`，新请求 block table 与调度见 `:1217–1245`；零 token 保护见 `kv_cache_manager.py:528–534`，受限后的分配见 `:777–823`；直接 hot 路径见 `single_type_kv_cache_manager.py:888–890,932–943`。

验收需先用 CPU 假 scheduler 重建 31 已验证、末条阻塞、首步退休预留以及第二步正确 hold/恢复，同时覆盖无足够页时仍退出。后续 GPU 门槛需核对四 rank 读回和实际 worker block tables、原生 reclaim/host valid、逐请求 D1 唯一次、512 个输出与真实 Graph bucket，以及共同客户端窗。若仍停滞，用终止回执报告限制条件，保留 C31 备用结果。
