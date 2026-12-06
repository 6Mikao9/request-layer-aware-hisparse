# GLM-5.3 TP4 side-stream：剩余优化空间和 resolve 侧流

2026-12-05。承接[差距归因](glm53-tp4-side-prefetch-gap-analysis-20261205.md)，回答 [issue #17](https://github.com/6Mikao9/request-layer-aware-hisparse/issues/17) 的两个问题：side-stream 还有没有优化空间，能不能接近全驻留。

本文的数字都来自已入库的[归因结果](../../results/glm53-tp4-side-prefetch-20261205/gap-analysis-20261205.json)和[重叠 profile](../../results/glm53-tp4-side-prefetch-20261205/profile-overlap.json)。这次没有新的 A100 实测。代码和 CPU 测试已完成，标为“估算”的数值要等 A100 验收。

## 结论

1. 还有一处明确的优化。side-stream v2 只把 gather 放到了侧流，follower 组的 resolve 仍在计算流上执行。fixed 两臂每步有 3 次这样的 resolve，合计 92 µs，全部在关键路径上。async 下 side 比 resident 慢 120 µs，这 92 µs 是其中最大的一项。
2. 本次改动新增 `VLLM_GLM_SIDESTREAM=2`（下称 v3），把 resolve 也放到侧流，和 gather 排在同一条链上。按现有 profile 估算，side 与 resident 的 p50 差距会从 0.120 ms 降到约 0.04 ms（0.7%），估算区间 0.03–0.05 ms。
3. 在这个工作点（B4，每步 6 次 gather 合计 66 µs）可以做到离全驻留 1% 以内，做不到完全相同。v3 之后剩下的差距侧流管不到：它在 Graph 之外，约 60 µs，尚未拆分。
4. sync 口径下 5% 的差距是调度空闲，和侧流无关，归因文档已有结论。比较时继续用 async。

## async 下的差距分解

三臂 async p50：resident 5.949 ms，serial 6.111 ms，side v2 6.069 ms。下表把 fixed 臂与 resident 的差距拆开，单位 µs。前三行是 profile 里的内核时间，“其余”是实测差距减去前三行。

| 项 | serial | side v2 | side v3（估算） |
| --- | ---: | ---: | ---: |
| follower 组 resolve 中没有并发计算的部分 | 92 | 92 | 约 8 |
| gather 中没有并发计算的部分 | 52 | 8 | 约 8 |
| resident 臂自己的 resolve | −43 | −43 | −43 |
| 其余（Graph 外的 CPU 和 host 工作、并发核之间的相互影响） | 61 | 63 | 63 |
| 与 resident 的 p50 差 | 162 | 120 | 约 36 |

- fixed 臂只有被卸载的组走 HiSparse 的 resolve。S6 的 6 个卸载层分属 owner 2、6、10 三个组，所以每步 3 次，平均每次约 31 µs。resident 臂 5 个组各做一次只含地址转换的 resolve，合计 43 µs，平均约 9 µs。
- v2 的 `FollowerPrefetch.submit` 先在计算流上调用 `_resolve_residency`，再记录 `plan_ready`，侧流只跑 gather。捕图后 resolve 是计算链上的一个节点，它执行时 attention 和 MoE 都在等。
- resident 臂的 resolve 也在它自己的关键路径上：固定版本的 `swap_in` 在组首提交 resolve 后立即等待本层事件。所以这一行按 −43 计入。v3 把 fixed 臂的 resolve 移走之后，fixed 臂在这一项上比 resident 臂少。
- v3 的“约 8”是按 gather 的实测类推的。v2 里 gather 每步有 7.8 µs 没有并发计算，三个组各约 2.6 µs，是侧流链开始到计算流下一个核开始之间的空档。v3 里这个空档落在 resolve 上。表里保守地给 resolve 和 gather 各留了 8 µs。
- 表中的 36 µs 是移走的时间全部兑现时的值。兑现率可以参考 serial 到 side v2 的那一步：gather 从关键路径上移走 44 µs，p50 实测快了 42 µs。resolve 移走 84 µs，按同样比例折算是 80 µs，对应差距约 40 µs。

## 为什么 resolve 可以移到侧流

resolve 读 owner 这一步的逻辑 Top-K 和 follower 组的槽位状态（`device_global_indices`、`lru_slots`），写出本组的物理索引和换入列表。换入列表只给本组的 gather 用，物理索引只给本组 follower 的 attention 用。

- 侧流先等 `plan_ready`。这个事件在 owner 的 `_forward_bf16_kv` 里记录，此时 Top-K 已经算完。
- 每个 follower 在 attention 前等自己的 ready 事件。ready 事件在侧流上排在 resolve 之后，所以 follower 读到的一定是这一步的结果。
- 计算流上会改写这些输入的只有两处。一处是下一个 owner 的 indexer，它在本组最后一个 follower 的 attention 之后。另一处是 forward 结束后的 `invalidate_written_slots`，固定版本在 `finish_forward` 里调用。两处都排在本组 follower 的等待之后，也就排在 resolve 之后。
- resolve 用的都是预分配的工作区，不在侧流上申请显存。
- 原生的 `_resolve_and_stage_group` 本来就在 copy stream 上跑 resolve，然后由组首立即等待。v3 用的是同一个算子，区别只在等待的位置。

以上是对照公开的固定版本 `neuralmagic/vllm@e8ef1e07` 核对的，其中 `vllm/v1/hisparse/runtime.py` 的 SHA-256 与仓库记录的 `25914537…` 一致。kit 里的 `_resolve_residency` 多一个 `source_block_size` 参数，是更新的修订，仓库里没有它的源码。kit 中 `invalidate_written_slots` 是否仍在 forward 之后调用，要在 A100 上用输出 token 逐个比对来确认。

## 倒序卸载留出的余量

侧流能藏多少，取决于 owner 的 Top-K 到第一个卸载 follower 的 attention 之间有多少计算。S6 倒序 `[4,5,8,9,12,13]` 卸的是每组最后两层，owner 2、6、10 和它们后面的第 3、7、11 层都常驻。按每步 GPU busy 5.76 ms、14 层估算，owner 剩下的 attention 和 MoE 加上一整层常驻 follower 约有 0.7 ms。v3 每组的侧流链是 1 次 resolve 加 2 次 gather，约 53 µs，不到余量的十分之一。

所以在这个工作点上，resolve 和 gather 可以整条藏住。miss 流量变大时 gather 会变长，在侧流链超过余量之前，暴露的时间不会增加。如果卸的是紧跟 owner 的那一层，余量只剩 owner 自己的 attention 和 MoE，约 0.3 ms。

## 侧流管不到的部分

- **Graph 外约 60 µs。** `stage_at_resident_owner` 和 `early_result` 只在捕图时执行，Graph 回放时不跑 Python，所以这部分不是本仓库的钩子带来的。fixed 臂比 HMA 多出 host 组、hot 组和拆开的 resident 组，引擎每步要为它们准备 block table 和元数据，这是目前的推测。要确认需要 CPU 时间线：async 下对 serial 和 resident 逐步记录 `execute_model` 的墙钟，减去同一步的 GPU span。
- **零 miss 的 gather。** gather 核在 GPU 上读 miss 数，启动侧不知道这一步有没有 miss。不把计数读回 CPU 就没法跳过。
- **TP8 C9 倒序 S36 的 3.5 ms。** 本文的数据只覆盖 TP4 B4。同样的记账方法可以直接用：对每个 rank-step 统计 resolve 和 gather 各有多少没有并发计算，再和每组的余量比较。

## 改动

- `runtime/vllm_glm_layer_runtime.py`：`VLLM_GLM_SIDESTREAM` 取 0（原生串行）、1（v2，gather 在侧流）、2（v3，resolve 和 gather 都在侧流）。0 和 1 的行为不变，已有结果仍可复现。
- `runtime/vllm_glm_layer_overlay.py`：`install()` 时检查这个变量，其他取值直接报错。此前写错的值会被当作串行运行。
- `benchmarks/nsys_glm_side_overlap.py`：单独统计 resolve 核的时长和其中没有并发计算的部分，新增 `--resolves` 检查每个 rank-step 的 resolve 次数。resolve 核不再算作能覆盖 gather 的并发计算。v2 的 trace 里 resolve 排在同组 gather 之前，已入库的 88.3% 按定义不受影响，但没有用原始 SQLite 复算。
- CPU 测试：`runtime/test_vllm_glm_layer.py` 检查两种模式下 resolve 所在的流和事件顺序，`benchmarks/test_nsys_glm_side_overlap.py` 用合成的 Nsight 表检查统计。

## A100 上待做的验收

1. 用已冻结的 async kit（`$ROOT/glm53-tp4-async-kit-r1`）新建一份副本，把上面三个文件按仓库相对路径覆盖进去。确认 launcher 把 `VLLM_GLM_SIDESTREAM` 传进容器。
2. clean 四臂，async 开启：resident、serial（0）、side v2（1）、side v3（2）。每臂至少 3 次，交错运行。640 个输出 token 的 sha 应为 `bcf5e5d2f8650c1b`。
3. 给 v2 和 v3 各抓一份 profile，步骤同 [handoff](glm53-side-prefetch-handoff-20261205.md) 第 4 步，分析时用 `--gathers 6 --resolves 3`。
4. 建议的判据：
   - 输出 token 与基线逐个相同，每个 rank-step 有 6 次 gather、3 次 resolve，Graph4 回放。不相同就退回 v2。
   - `longest_rank_p50_us.resolve_uncovered`：v2 应接近 `resolve` 的全部（约 92 µs），v3 应降到 20 µs 以下。
   - v3 的 p50 中位数比 v2 低 0.05 ms 以上，算估算兑现。
   - 如果 profile 显示 resolve 已经被覆盖，p50 却没有变化（此前两次 repeat 的偏差是 0.02 ms），说明移走的时间被并发拖慢抵消了。这时保留 v2，下一步做上一节的 CPU 时间线。
