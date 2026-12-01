# MiniMax TP8 B32 复用同一 capsule 的随机层对照

当前 43,352,326,144 B/rank 的 TP8 B32 已观测到自动 D 在整轮 512 步全 T0，整步 34.2119 ms。按用户后续要求，跳过该预算下仅重复 T0 的随机种子，不再把它们当作有用的选层实验。当前用户范围为 A、D 和随机 D，原生 HiSparse B 不加入。12 月 1 日的开放环 D-v12 在 1.6/1.75/2 req/s 预热也均保持 T0；独立全驻留 A-v13 已完成，三个窗口均因队列增长而不满足稳态，和本页的固定 B32 实验是两个不同协议。

## 12 月 1 日：固定八层成本校准

自动 D 的诊断确认，最近 10 秒的 31 次 pressure 决策均由 throughput guard 留在 T0，不是 busy 或零截距造成。模型为 B35 首批八层预测 1.9623 ms 的附加开销；这还不是对应负载的实测。因此先做固定层校准，不修改成本参数来强迫自动卸载。

三次独立启动都用 D 稳态接收器：T0、训练先验的首批低 miss 八层、预声明 seed 20261130 的随机八层。复用同一份原生 TP8 prefill capsule 和 32 条独立的 24,931–29,054 token 请求，profile 预算 43,352,326,144 B/rank、host ratio=2、host 上限 64 GiB/rank、温度 0、完整 Graph 和原生 overlap。生成 512 个新 decode token，clean CUDA/host 计时窗口为 D33–D288；固定长度协议不作为自然 EOS 结果。

派生工具只冻结 initial/min/max level 和预捕图级别，保留原 profile、层序、工程开关及资源契约；每次新目录。首批八层为 `[2,1,15,0,18,58,47,3]`。三臂均不开 profiling；原始 SSE、输出、每 rank 驻留与容量回执留在私有工作区。输出差异允许项明确启用，严格 logits 等价尚未验证，不能声称无损性能资格。

比较最慢 rank 的整窗 CUDA/host 步时，不能把八个 rank 当八次重复。跨臂另核对完整输出后缀及首次分歧步。B32 固定波与到达率实验的 16 来源循环、B33→B35 准入不同：本轮仅给局部成本及名单影响的点估计，不直接证明自动策略收益，也不替代 `req/s → 稳态 tokens/s` 曲线。首轮 CPU 打包因缺少测试文件退出，未用 GPU；失败保留，后续实际三臂配置及无 GPU 准备均通过。

[固定配置派生](../../benchmarks/minimax_fixed_calibration.py) · [独立校准分析](../../benchmarks/analyze_minimax_fixed8_calibration.py) · [已完成的到达率结果](../../results/minimax-arrival-20261201/README.md)

三臂已完成并审计：T0 **34.213 ms**、低 miss T8 **36.410 ms**、随机 R8 **41.423 ms**。后两者均实际卸载八层；实际 main+index 池字节也相同。T8 的观测延迟比本次随机名单低 12.10%，但自由生成后缀不同，只有一波、一个随机 seed，不能直接作为已确认的自动吞吐提升。严格同前缀 logits/Top-K 比较器已通过 CPU 准备，尚未运行这一组 GPU 诊断。 [完整结果及限定](../../results/minimax-fixed8-20261201/README.md) · [固定 D/D 诊断比较器](../../benchmarks/minimax_fixed_d_teacher.py)

## 预算档

同一封存 B32 完成 512 步需 905,344 个逻辑行。预算档沿用 TP8、**host ratio=2**、同一 capsule、投影、Graph 和 overlap。以下为 CPU 几何预测，D 的热行分别取固定 B32 水位估计 150,272 和开放环观测参考值 225,536。

| GPU profile 目标/rank | A 逻辑行（相对需求） | D T0 / T8 / T16，热行 150,272 | D T0 / T8 / T16，热行 225,536 | R2 host 字节/rank |
| --- | ---: | --- | --- | ---: |
| 43,352,326,144 B | 940,800（+35,456） | 933,760 / 1,015,680 / 1,105,792 | 933,760 / 1,007,488 / 1,089,408 | 43,352,064,000 |
| **39 GiB（41,875,931,136 B）** | **908,672（+3,328）** | 900,992 / 974,720 / 1,064,832 | 900,992 / 974,720 / 1,048,448 | 41,873,571,840 |
| 38 GiB（40,802,189,312 B） | 885,376（−19,968） | 884,608 / 950,144 / 1,040,256 | 884,608 / 941,952 / 1,023,872 | 40,804,024,320 |

令 $M$ 为每 rank 的 profile 预算，$P=128$ 为页行数。主 K/V 每逻辑行 $60×2×256=30{,}720$ B，索引 $60×256=15{,}360$ B。A 逻辑容量为 $P\lfloor M/(46{,}080P)\rfloor$。R2 原生物理热行上限为 $N=P\lfloor M/(61{,}440P)\rfloor$，虚拟逻辑上限为 $2N$，主 KV host 字节为 $(2N+P)×30{,}720$。D 在 `index_vmm` 下锁定 $M/2^{21}$ 个物理块。对每个 K、V 和 index plane 加一页 padding，按对应 VMM 区间逐块取整，取总块数仍在预算内的最大 128 行倍数。索引 60 层常驻并计入预算。 [R2 原生布局](minimax-tp8-host-ratio-readiness-zh.md) · [物理预算与 VMM 布局](../../runtime/elastic_device.py) · [K-only 索引](../../runtime/minimax_index_vmm.py) · [逐 plane 块取整](../../runtime/elastic_memory.py) · [CPU 重算数据](../../results/minimax-fixed8-20261201/pressure-budget-r2.json)

**优先只试 39 GiB 的自动 D。** 同上下文全驻留 A32 在几何上能容纳，但只余 3,328 行，实际启动、原生准入和 512 步全程仍须验证。38 GiB 的 A32 少 19,968 行，只适合作为独立 D 压力诊断。两档预算的 D T0 均不足以承载全部历史、满 B32 完成 512 步。实际可能切到非零卸载，也可能无法保持满 B32 或顺利完成。几何上可容纳的 T8 无法保证及时切换或出现稳定混合测窗。

固定波限制最多 B32，开放环曾出现的 B33→B35 候选不能套用。控制器用活页最高地址、已用行、按请求顺序的未分配需求、64 步增长预留及热行水位筛选批量，再由 throughput guard 比较可行批量的预测吞吐。在旧开放环拟合下，B31→B32 为通过 2% guard 仅容许约 0.135 ms 额外成本。这是敏感性示例，固定波的实际拟合和候选可能不同。切级还要通过运行时映射与 overlap 依赖检查。 [容量、准入与 guard](../../runtime/elastic_policy.py) · [切级保护](../../runtime/elastic_device.py)

## 少重载的顺序

1. 用原 TP8 capsule 和同一 native P 参考冻结 39 GiB、R2 资源回执及自动 learned pair，先只运行 D，复用 prefill。核对所有 rank 的实际 B、逻辑和热池容量、候选及最终提交的级别，以及预声明窗口内持续非零卸载和实际 miss。证据齐全后再用同预算启动 A 或首个随机种子。三个预声明 seed 为 20261130、20261131、20261132，仅测一个时按单种子诊断报告。严格选层消融要求同实际 T，自动策略实现不同 T 时只比较整体策略。 [随机配置生成器](../../benchmarks/minimax_random_residency.py) · [开放环压力证据](../../benchmarks/minimax_arrival_pressure.py)
2. A 的固定预算启动接线已补充，仍必须读取所有八个 rank 的实际回执，不能以环境变量代替证明。D 和随机也需分别核对 profile target、实配池容量和每步 T；相同 profile target 不意味着各布局取整后物理字节完全一致。保持全量 Graph、overlap、512 个新 token 和相同数值门槛。 [A 启动](../../benchmarks/minimax_resident.py) · [D 启动](../../runtime/launch.py)
3. 新准备代码支持 `--warm-steps 415 --steps 96 --stream`，预声明 clean CUDA/host 窗口 **D416–D511**。起点在 D416 forward 前，终点在真实 D512 forward 前；默认仍为 warm=32、steps=256，不改变历史口径。`warm+steps` 必须小于512，`416+96`会拒绝，不能虚构 D513。客户端窗口相应使用 `summarize(events, 415, 96)`，保留完整512新token的事件。独立 Nsight 可使用 D416:511，仍须真实后继步。新参数及汇总目前仅经过CPU验证，需新冻结源码包，不能覆盖已完成跑次或教师 v5 包。 [客户端窗口](../../benchmarks/pd_client_cadence.py) · [worker 窗口](../../benchmarks/minimax_steady_window.py)
4. `dwell_steps=512` 约束降级回填，不阻断压力下的升层。D 启用 `MM_STEADY_RESIDENCY=1` 并核查八 rank 的 `transition_trace`、512 步实际 Graph、晚窗无后续切换，A 不启用该观测器。如果晚窗没有观察到 T8 或各臂 T 不同，按真实状态报告。B48 是独立高压续做，需要重新 P，目前无需启动。 [策略控制器](../../runtime/elastic_policy.py) · [TP8 运行手册](../../benchmarks/minimax_tp8_long_readiness.md)

晚窗的 `window_residency` 从已有CPU驻留收据重建所有rank的实际层名单，检查完整512步、实际batch、窗内提交和回填，以及rank一致性，不在模型内增加探针。D512名单变化不计入D416–D511的驻留统计，但其forward前管理可能已落入计时，另以 `lookahead_boundary_management_possible` 标记。无名单变化不等于没有控制器开销；需要结合管理日志排除切换邻近时间，不能单凭该字段宣称稳态。
