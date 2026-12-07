# MiniMax TP8 虚拟 PD 导入诊断

![每 rank 的导入与 Graph 计时](arrival-import-profile-v2.png)

真实从 agent 工作负载取样的 25–29K 输入，TP8、CUDA Graph 和原生 overlap。预检未通过后停止提交新请求，Nsight 捕获早期排空阶段。10.03 s 的采集对应两端各去除 0.5 s 后的 9.03 s，每 rank 保留 7 次完整导入与 107 次完整 Graph。 [聚合数据](arrival-import-profile-v2.json) · [PDF](arrival-import-profile-v2.pdf) · [绘图脚本](plot_arrival_import_profile.py)

- 完整 commit 的 rank 内中位数为 **393.17–394.25 ms**，whole restore 为 **309.32–369.06 ms**，TP agree 为 **9.84–68.35 ms**。这些范围取自 8 个 rank 的中位数。restore 和 agree 是 commit 内的阶段，中位数不能相加重建总耗时。whole restore 含校验、CPU 主 KV 拷贝和 GPU 索引传输提交等步骤。在 CUDA API 外度过的墙钟时间也包含控制、CPU 工作以及观测开销，无法全归给 CPU 拷贝。
- commit 内的最终 `cudaEventSynchronize` API 调用中位数为 **8.20–11.02 µs**。这描述该 API 本身的主机调用耗时。此前的传输提交、其他同步、等待 rank 到齐及上下文中的其余工作需要各自的归属证据。
- profile 中每 rank 的 Graph GPU span 中位数约为 **55.03–55.04 ms**。span 是该次重放首个 GPU 活动开始到最后一个活动结束的跨度。kernel sum 会重复计入并行区间，kernel union 则只计 kernel 活动区间并集。它们与 Graph span 具有不同的时间边界。

这次采集用于定位导入和提交路径。排空期数据不纳入开放环 reqs/s 曲线，也不据此推算端到端提速。
