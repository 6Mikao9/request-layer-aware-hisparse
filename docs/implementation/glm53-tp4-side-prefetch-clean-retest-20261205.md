# GLM-5.3 TP4 side-stream：clean 三臂复测

2026-12-05 20:28–21:00，A100 GPU 0–3，TP4，14L，S6 倒序 \`[4,5,8,9,12,13]\`，B4/Graph4，4 条封存 P，160 D token，async 关闭，无 profiler。
复测对象：分支 \`codex/glm53-side-prefetch-20261205\` 的 side-stream v2（\`runtime/vllm_glm_layer_runtime.py\` 与 kit 内哈希一致）。

## 结论

side-stream v2 **没有接近全驻留**：p50 与 serial 持平或略差，比 resident 慢约 0.5–0.6 ms（5%）。它的 gather 重叠已经做到（88.3%，68 µs/步中只剩约 7.8 µs 未覆盖），因此剩余差距不在搬运副本上，而在固定层卸载路径的非 copy 开销（解析、分组、CPU/事件）。本点不能用 side-stream 追平 resident。

## 数据

同一 trial：\`$ROOT/glm53-tp4-side-clean2-20261205-202853\`；先前的 clean 点来自\`clean-summary.json\`。

| 臂 | p50 样本（ms） | 中位 p50 | 吞吐 |
| --- | --- | ---: | --- |
| HMA all-pages resident | 10.408 / 10.394 / 10.468 | **10.408** | 379–382 tok/s |
| Fixed S6 serial | 10.965 / 10.928 / 10.946 / 10.901 | **10.937** | 363–366 tok/s |
| Fixed S6 side-stream v2 | 11.005 / 10.933 / 11.317 / 11.233 / 10.971 | 10.97–11.09 | 354–365 tok/s |

- 全部 640 个输出 token 在 resident/serial/side 之间逐 token 相同（tokens JSON sha256 一致）。
- 固定两臂的 import host-only rows 合计同为 638,976（4 rank × 159,744），resident 为 0；placement 层集合相同。比较口径成立。
- side-r2/r3（11.32/11.23）比同窗口 serial 高 0.33–0.37 ms；未发现其他全局干扰，暂按 side 臂方差处理。
- side-r5（16.59 ms）与第三方任务在 21:00 前后占用 GPU 0–3 重合（39–43 GB），判为污染，剔除。
- 同窗口对照：r1 side +0.005 ms vs serial；r2 +0.370；r3 +0.331；先前点 +0.040。side 从未更快。

## 归因

分支 profile：每 rank-step 6 次 captured gather，gather 总时长 67.9 µs，重叠 59.5 µs，未覆盖 7.8 µs；clean p50 差 597 µs。gather 最多只能贡献 68 µs，且大部分已被隐藏，所以：

- 侧流已把能藏的 copy 藏掉了，收益上限约 60 µs；实测被事件/流开销抵消，净收益为 0。
- resident 少的约 0.5 ms 是整条卸载机制的成本（每步 resolve、host 页表、hot 分组、Python/事件），不是 copy。
- 下一步应做 serial vs resident 的同状态 profile，按 kernel 类别拆 resolve/attention/MoE/collective 与 CPU step 时间；在确认成本归属前继续调 side 队列或 gather 核不会改变这个差距。

## 证据

远端 trial：\`/mnt/adminserver-nfsrdma/liuyuntao-hisparse-experiments/glm51-glm53-adapt-20261201-agy/glm53-vllm/glm53-tp4-side-clean2-20261205-202853\`（logs/、out/）。
运行窗口内第三方任务开始占用 GPU 0–3，窗口结束后未再启动本实验；容器均已退出。

## 补充（2026-12-05 22:10）

本文的 5% 差距是在 async scheduling 关闭时测得的。后续归因（[gap analysis](glm53-tp4-side-prefetch-gap-analysis-20261205.md)）显示该差距主要是同步调度的 GPU 空闲，不是卸载路径本身：开启 async 后 resident/serial/side 分别为 5.95/6.11/6.07 ms，fixed 与 resident 只差 2.0–2.7%，side 比 serial 快 42 µs。
