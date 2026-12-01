# A100 上的 PR #14 验证

> **当前优化进度（2026-11-30）：** 正式后续改用 16–32K 真实输入，并加入三个固定种子的随机选层驻留对照。旧 TP4 B32 低于 40 ms 目标尚未达成；批量备份已过单卡逐字节门槛，整模正确性与收益仍在核验。新旧输入和 TP 配置分别报告。[长输入、随机对照与当前进度](../../docs/implementation/minimax-long-b32-optimization-20261130-zh.md)。

> **基线结果撤回及修复诊断（2026-11-30）：** 固定 A100 vLLM 适配把 `resident_null_block` 错传为 `128`（实际为 `0`），并以 decode 也存在的 `row_mirrors` 反复清空热状态。旧 C 臂速度退出胜负表；原始记录保留。两项修复、原 gather 不变的 B31 clean 为 **37.2726 ms/步**，未见单 token 塌缩，但输出分叉与独立原生续写尚未验收，正在补 Nsight 和真实 hot KV 内容抽查。该数字仍非正式基线，也不能与不同 B、不同 KV 预算的 D/E 直接判胜负。详见[错误范围、CUDA 实测与诊断](minimax-null-block-audit-zh.md)及[最新回执](minimax-lifecycle-fix-diagnostic.json)。下文旧 C 数值仅作历史记录。

代码审查见[Issue #13 对照矩阵](../../docs/implementation/issue13-pr14-audit-zh.md)。本次比较的对象为 SGLang 的逐层卸载和本地 SM80 适配的 vLLM Hybrid HiSparse。两端使用相同 MiniMax-M3.1-Flash 权重和 BF16 KV。

[三模型正式实验设置](../../benchmarks/pr14_three_model_pd_zh.md)覆盖五臂、低中高压力、虚拟 PD、CUDA Graph、调度重叠以及配对 profiling。下面的合部署服务数据和旧实现结果保留各自原始测量口径。

## 最新：B32 固定状态窗口与切换分别报告

同批 32 条 agent 请求、TP4、Graph＋overlap、提前 P 后纯 decode：D/E 从卸载 32 层在 D169 切到 40 层。排除共同保护区 D161–176，固定状态窗口的波次 TPOT 如下；原生 B 使用完全相同的时间窗口。

| 窗口 | 原生 HiSparse B | 逐层性能版 D | 逐层平滑版 E |
| --- | ---: | ---: | ---: |
| D33–160，D/E 卸载 32 层 | 53.0050 ms | 42.3656 ms | 42.7084 ms |
| D177–288，D/E 卸载 40 层 | 56.7463 ms | 47.2579 ms | 47.7943 ms |

D169 管理函数的最大 rank 持续时间分别为 D **340.068 ms**、E **332.018 ms**，单独计入切换表，不从整段时间里减去后伪造稳态。保护区尚未由 Nsight 精确定位，以上仍是单轮诊断；多臂输出不完全一致，精度未验收。

vLLM C32 在 31/32 导入完成后停在全批接入屏障，不能据此认定原生容量上限是 31。C31 的两个相同序号窗口分别为 **24.0423 / 23.6263 ms/步**，整段为 **23.8233 ms/步、1,309.61 token/s**。相较 C24 的 33.0606 ms/步，这一非单调读数标为 **异常待同配置复核，不用于胜负判断**。C31 的 GPU KV 预算较大，且 31 条均与原生 P 续写分歧，仍需控制变量和精度核验。

C31 首次运行在 decode 后期被尾页状态检查误拦；修正观测器后，新目录已完成全部 31×512 个新 token 并退出。原生分配/调度未改，B32 接入问题仍独立待解，两个失败目录都保留。[C31 完整回执](minimax-tp4-c31-auto-native.json) · [B32 接入诊断](../../docs/implementation/vllm-staged-admission-b32-zh.md)

[详细设置、分段结果与切换分析](framework-alignment-zh.md) · [B/D/E 回执](minimax-tp4-bde32.json) · [重算结果](minimax-tp4-b32-regimes.json)

![固定状态、待同配置复核的 C31 与管理事件](minimax-tp4-b32-regimes.png)

## 最新：B24 固定索引分区已修正

逐层性能版 D 为 **33.2142 ms/步**，平滑版 E 为 **32.8987 ms/步**；四 rank 的 512 步全部常驻。旧同批全驻留 A 为 32.6817 ms，vLLM Hybrid C 为 33.0606 ms。两版修正前分别为 36.2113 / 39.1523 ms，且提前卸载。GPU KV 预算未增加；改变仅为 `index_vmm` 索引物理池开关，不是跨层共享 LRU，也不能将其改善全部归因于选层算法。输出一致性未验收，仍是单次性能诊断。

[详细报告及限制](framework-alignment-zh.md) · [新 D/E 全 rank 回执](minimax-tp4-marlin-indexvmm24.json)

![索引物理池修正前后](minimax-tp4-index-vmm-alignment.png)

## 修正前：Marlin B24 五臂已完成

共同客户端 D32→D288 波次 TPOT：A 全驻留 **32.6817**、B 原生 HiSparse **48.0316**、C vLLM Hybrid **33.0606**、D 逐层性能版 **36.2113**、E 平滑版 **39.1523 ms**。D 全程卸载 24 层；E 在 D185 从 24 层切到 32 层；C 从 D44 首次观测到 mixed prompt。均提前 P，Graph＋overlap，0.94 自动定容，未手设总 token 上限。

同引擎 D 的实测吞吐比 B 高约 32.6%，本轮还没有胜过 C。A24 已证明同一总 KV 预算可全驻留，而 D/E 的固定索引分区使主池提前不足。C 仍比 D/E 多约 2.372 GiB/rank GPU KV。B24 多臂完整续写不一致，性能仍属诊断；没有宣称精度无损或统计显著。

[完整结果、容量原因与后续开关](framework-alignment-zh.md) · [SGLang B24 聚合](minimax-tp4-marlin-abde24.json) · [C24 聚合](minimax-tp4-c24-auto-native.json) · [共享物理预算的历史容量算术](minimax-tp4-b24-index-vmm-capacity-bound.json)

**索引分池修正进度：** 可选 `index_vmm` 已实现，默认关闭；A100 上原生子池和完整池构造两次小规模 GPU 门槛通过，各有 4 次 CUDA Graph 重放。整模 B24 复测现已完成，结果和限制见本文开头。[GPU 回执与源码哈希](minimax-index-vmm-gpu-gates.json)

![投影后端对齐后的速度与容量](minimax-tp4-marlin-pressure.png)

[矢量图 PDF](minimax-tp4-marlin-pressure.pdf)

## 11 月 30 日最新结果

**Marlin TP4 整模 B16。** SGLang A/B/D/E 四臂已完成同一批 16 条请求，每条生成 512 个新 D token。共同客户端 D32→D288 波次 TPOT 分别为 A **26.9347**、B **38.2883**、D **27.0685**、E **26.9702 ms/步**。D/E 的 512 步全部常驻。四臂完整输出两两 16/16 一致，独立同后端原生 prefill 续写仍待验收。实测注册模型存储为 **58.5621 GiB/rank**，仅比 C 多 44.24 MiB。自动定容的 C16 仍比 Marlin A 多 **2.219 GiB/rank** 的 GPU KV。[四臂实测与存储回执](minimax-tp4-marlin-abde16.json) · [框架对齐说明](framework-alignment-zh.md)

![同 Marlin 后端的 TP4 B16 结果](minimax-tp4-marlin-b16.png)

[矢量 PDF](minimax-tp4-marlin-b16.pdf)

**原生自动定容 C24 已完成。** 客户端波次 TPOT 为 **33.0605756 ms/步**，窗内实际接收 **731.966 token/s**。首个记录到 mixed prompt 的快照在 D44，实测 GPU KV 为 **14,780,989,440 B/rank**。24/24 条从 D1 与独立 P 续写分歧，读数仅作性能诊断。D/E B24 也已完成，见上方总表。[C24 公开回执](minimax-tp4-c24-auto-native.json)

## 历史 BF16 投影与等 KV 诊断

**BF16 投影 B16。** SGLang A/B/D/E 使用同序 16 条请求和每条 512 个新 D token，四臂输出逐请求 16/16 一致。统一客户端 D32→D288 波次 TPOT 为 A **27.2092**、B **38.4694**、D **29.8814**、E **31.2171 ms/步**。D 测窗含 16→24 层切换，E 测窗固定卸载 24 层。[历史 SGLang 四臂结果](minimax-tp4-aligned-abde-b16.json)

同模式自动定容 C16 已完成，客户端波次 TPOT 为 **26.38818 ms/步**，GPU KV 为 **14,615,838,720 B/rank**。512 轮均为 B16，已导入的 prompt 页全程常驻。等 KV 诊断为 **21.44822 ms/步**，实测 8,914,206,720 B/rank。两轮均有 16/16 条从 D1 与独立 P 后缀分歧，两轮之间完整输出也无一匹配，读数限于性能诊断。[自动定容 C16](minimax-tp4-c16-auto-native.json) · [等 KV C16](minimax-tp4-c16-kvmatched-native.json)

历史 BF16 投影 B13 中，D 的 512 步全部常驻，客户端波次 TPOT 为 **24.6370 ms/步**。E 在 D121 首次进入 mixed，含切换测窗为 **26.8938 ms/步**。[B13 回执](minimax-tp4-aligned-de-b13.json)

**历史跨框架显存核查。** 这轮审计使用 SGLang 的旧 BF16 投影后端，对两端真实模型加载的注册参数和 buffer 按底层 storage 去重。两端均为 TP4、同一 checkpoint、BF16 KV，四个 rank 各自得到一致的下列结果。GiB 均为 2³⁰ 字节。

| 实测项目（每 rank） | SGLang | vLLM Hybrid | 含义 |
| --- | ---: | ---: | --- |
| 注册 CUDA 模型存储，按底层 storage 去重 | 60.9758 GiB | 58.5189 GiB | 实际相差 2.4569 GiB，不能用两种框架原始日志的不同统计口径代替 |
| MXFP8 Linear 及共享专家的实际存储 | 4.9834 GiB，展开 BF16 | 2.5696 GiB，Marlin 压缩布局 | 这一组解释约 2.4138 GiB 差额；其余模型差额约 44.12 MiB |
| 历史自动定容后的 GPU KV（主 KV + 索引） | 约 6.42 GiB | 约 13.6–13.8 GiB | 同设 0.94 不等于相同 KV 字节预算，B 与工作区会影响具体值 |

另一次仅初始化通信、在加载权重前主动退出的审计，将 SGLang rank 1 约 6.01 GiB 的启动占用定位到通信组构造：默认 WORLD 约 0.955 GiB，额外 WORLD device 约 0.813 GiB，TP device 约 0.814 GiB，PyNCCL 约 0.881 GiB，其余 TP 初始化约 0.045 GiB；`attn_cp`、`moe_dp`、`moe_ep`、`pp`、`self_pp` 五个单成员 NCCL 组各约 0.500 GiB。这是各阶段 driver free 的差分，不是传输字节，也不是运行时耗时。部分通信结构确实需要保留，不能直接把总额当作可回收显存。

第一版审计在选定 rank 设备之前查询 driver memory，会额外建立默认 GPU0 context；该跑次的 GPU0 容量和所有性能读数全部排除。模型 storage 汇总只读取元数据；后续通信审计已修正取样位置，并主动止于权重加载前。诊断没有更改或覆盖原始 clean 跑次。[实际存储与阶段计数](minimax-tp4-framework-memory-audit.json) · [通信构造阶段明细](minimax-tp4-communication-memory-audit.json)

对照约定更新如下：

1. **统一 SGLang 后端。** 最新 A/B/D/E 四臂共用 Marlin 和单成员通信组复用，实测模型存储见上方整模结果。
2. **同 HBM 自动定容是系统主比较。** 报告各引擎实际容量和绝对性能。等 GPU KV 字节单列为机制诊断。历史 BF16 B16 的 SGLang 主 KV 与索引合计为 A 8,912,240,640、B 8,916,172,800、D 8,915,648,512、E 8,907,522,048 B/rank。C 显式预算实测 8,914,206,720 B/rank，包含热池，比该轮 D 少 0.0162%，比 E 多 0.0750%。host、元数据和暂存另列。[容量分项及回执](framework-alignment-zh.md)
3. **同引擎全驻留对照测额外成本。** 保持投影和 attention 后端一致，在同 B 下报告每种 KV 机制相对全驻留的增量。全驻留不可行时记录容量边界。C 自动定容的全驻留 prompt 仍走 Hybrid HiSparse，关闭 HiSparse 的同引擎对照需另验。

**单成员通信组复用的实际门槛。** 默认关闭的 `HISPARSE_REUSE_SINGLETON_NCCL=1` 只用于固定 worker 首次启动；五个逻辑组仍保留独立 Gloo 对象，成员和非成员一致跳过重复 NCCL 创建，初始化后恢复原生 `new_group`，退出按引用计数销毁。原 TP 多成员通信路径不改。首次 GPU 门槛因固定镜像的 Torch 增加 `sort_ranks=True` 参数而保守回退，未发生复用；失败输出保留。显式适配该默认参数后，四 rank 均验证五个逻辑组共享一个单成员 device group，all-reduce/all-gather 逐值一致，三次 CUDA Graph replay 通过；初始化后每卡可用显存相对原路径恰好多 2.0000 GiB。该门槛主动在权重加载前退出，**不是整模型吞吐或推理精度结果**。13 项相关 CPU 测试通过。[四卡通信门槛](minimax-tp4-singleton-nccl-gate.json)

**整模型 E/B10 复验已完成。** 同一 10 条真实请求、TP4、0.94 自动定容、hot4096、Top-K2048、虚拟 PD、overlap、每条 512 个新 D token；只增加上述框架通信组复用，启动显存审计不进入逐步测量路径。GPU 主 KV 加索引从 6,894,256,128 增至 **8,915,648,512 B/rank（约 8.30 GiB）**。此前 E/B10 在 D225 转 mixed；现在四 rank 的 512 步全部为 level 0、完整 Graph，无切换。10/10 条输出与旧 E/B10 的完整输出散列一致，但独立原生精度仍未验收。D33–288 的最慢 rank 窗口为 21.9239 ms/步、456.12 token/s，四卡 SM 时钟采样均为 1410 MHz。这证实**框架启动占用曾让 E 过早切换**；不是逐层策略本身的加速，旧 E/B10 含切换的测窗不能当作稳定 mixed 对照。当时以 8,915,648,512 B 为 C 的新预算目标。后续 C16 实测为 2,267 块、8,914,206,720 B，B16 各 SGLang 臂的实际容量见上方对照。[整模状态、容量及测窗](minimax-tp4-singleton-nccl-e10.json)

**同引擎全驻留交错复测。** `minimax4-low-abba-st4tkrmz` 按 A1→D1→E1→E2→D2→A2 执行，六轮均正常完成。TP4 B8、虚拟 PD、完整 CUDA Graph、overlap、0–3 卡/NUMA0、0.94 自动定容，预热 32 步后测 256 步。A 的最慢 rank CUDA 窗口折算为 19.63203–19.69826 ms/步，自动全驻留 D 为 20.44155–20.45756，E 为 21.71408–21.72443。差距在反向次序仍存在，继续按实现额外开销分析，不归于必须发生的 host 换入。[六轮聚合](minimax-tp4-b8-resident-repeat.json)

**全驻留优化的 clean 实机结果。** 同一 TP4 B8、固定输入顺序与 512 个新 D token，32 步预热后测 256 步。下表全部取最慢 rank 的 CUDA 窗口。A 交错复测为 19.63203–19.69826 ms/步，本组夹测 A 为 19.69208 ms/步。

| 跑次 | 关闭逐步写回 | 启用 smooth resident Graph | 启用 resident 融合写入 | ms/步 | 与 B 后缀一致 |
| --- | --- | --- | --- | ---: | ---: |
| D 写回消融 | 是 | 不适用 | 否 | 19.99066 | 8/8 |
| E 快速 Graph 消融 | 否 | 是 | 否 | 20.44621 | 0/8 |
| E 两项组合 | 是 | 是 | 否 | 20.02561 | 8/8 |
| D 优化组合 | 是 | 不适用 | 是 | 19.65855 | 8/8 |
| E 优化组合 | 是 | 是 | 是 | 19.75058 | 8/8 |

D 优化组合落在 A 的交错复测范围内，E 优化组合比该范围上沿高约 0.052 ms/步。E 只启用快速 Graph 的跑次在第 2–181 个输出位置之间首次分歧，速度读数仅保留为诊断，尚不能归因到单一开关。其余相符跑次只核对了 B 参考，独立原生续写待验收。E 融合版的 Nsight 已采集，固定 SM 时钟门槛未通过，只用于确认执行路径。D 新一轮 profile 已完成，但 SM 时钟在 1155–1410 MHz 变化，同样仅作路径证据。两臂各 124 个 rank-step 均有每层一次原生融合写入，共 60 次/步，未出现热池路由或换入核。[实机消融汇总](minimax-tp4-b8-resident-optimized.json) · [全驻留快速路径](../../docs/implementation/resident-fastpath-zh.md)

**低压自动容量选择已跑通 D/E。** `minimax4-auto-b8-5m1sd502` 以全部 60 层可管理、level 0 起步、自动容量压力策略运行；没有冻结卸载层数。相同 TP4 B8 请求的四 rank 在放行及结束时均为 level 0，全部层常驻。D/E 干净 CUDA 窗口分别为 20.57075 / 21.71600 ms/步，8/8 条续写后缀均与原生 B 参考一致；这不替代独立原生参考验收。两版均完成独立 Nsight 采集，profiled 的整窗读数不作性能值。该轮保留物理容量和吞吐保护，明确关闭尚未校准的 SLO 准入，因此只能验证容量压力下的自动选择。[自动容量结果](minimax-tp4-b8-automatic-capacity.json)

**11 月 30 日首次 mixed 边界进度。** 固定 context 上限 12,928、真实 8–12K 输入的同序嵌套前缀，TP4 / hot 4096 / Top-K 2048 / 0.94 自动定容；虚拟 PD，512 个新 decode token，测窗 D33–288，全 Graph 与 overlap。未设置 `max-total-tokens`。C 由 r29 原生 resident-first 决定放置；D/E 从 level 0 按容量压力自动切级，关闭未校准的 SLO 准入。

| 实现 | 已确认全程驻留的 B | 已观察到 mixed 的 B | 实际状态 |
| --- | --- | --- | --- |
| C：vLLM Hybrid | 8、16，限已导入 prompt 页的观测 | 待测 | 512 步内无完成回收；测窗每 rank 256 步完整 Graph |
| D：性能优先逐层卸载 | 8、9、10 | 待测 | 四 rank 的 512 步均为 level 0 |
| E：平滑切换逐层卸载 | 8、9 | **10** | 四 rank 从 D225 开始卸载 8 层，先前为全驻留 |

E 的 B10 测窗横跨切换，不能将 22.6927 ms/步当作稳定 mixed 性能。B1–7 不在此次实测范围。C 当时已完成 32 条独立原生 P，旧 C16 的客户端读数为 26.9061 ms/步、594.66 token/s，输出一致性未验收。C24 运行前估算 512 步最多约需 1,968 个 host 页，超过当时配置的 1,753 页，因此后续 C24 提高了 host 预算，实测见顶部。该估算描述 host 容量风险，GPU 驻留压力由实际放置回执判定。

同为 0.94 HBM 比例，C 日志的 GPU KV 预算约 13.799 GiB/rank，SGLang A/B/D/E 的 main+index 约 6.42 GiB/rank；跨引擎不能直接当作相同 KV 字节预算。D/E 还存在索引预留、2 MiB chunk 舍入与 E Graph anchor 的容量成本。B8 C 客户端为 19.6815 ms/步，但 8/8 输出与其 P 后缀不同；独立精度仍未验收。当前进度不支持“跨过 mixed 边界即已胜出”。[原始聚合及边界证据](minimax-tp4-mixed-boundary-progress.json)

**为什么零 miss 仍可能有 gather 核。** 已核对当前实测 r29 源码及此前归档：`_resolve_and_stage_group` 在 resolve 后调用 `_swap_rows`，后者调用 `hisparse_gather_compact`；启动侧只跳过零请求或零 Top-K，没有读取 GPU 上的 miss 数来跳过核。resolve 的全驻留分支只做地址翻译，写零 swap count 并跳过 hot LRU 扫描。gather 核读取 `miss_counts[row]`，只有 `col < miss_count` 才执行主机 KV 读取和热池写入。因此全命中时仍可能保留 Graph 节点调度、读取计数和退出成本，不能称为 PCIe 数据传输或传输 RTT。下文强制 host 导入跑次的 0.115009 ms 不能被解释为零 miss 固定开销。

**vLLM 自动驻留复测完成。** `minimax-c4-auto-b8-9erl7dw7` 的 clean/profiled 两轮分别通过全部 32 个导入读回；八请求均走原生 resident-first，四 rank 的 host-only 历史层行均为 0。clean 客户端平均步间隔为 19.87731 ms、402.46891 token/s；profiled 证明四 rank 各 512 个新 D 步，首个预热步 eager，之后 511 步完整 Graph，预热后的 480 步全部为 Graph。两轮配置配对散列一致。Nsight 第 34–64 步的每步最慢 Graph rank 上仍各有 60 次 resolve 和 gather，核时长和的跨步中位数分别为 255.710 / 115.102 µs，gather 平均约 1.918 µs/层。这里只实测了全驻留导入和核时间，没有逐步捕获 miss count，不能把核时间当传输字节或暴露等待。自动导入期间禁止回收未验证页，需要导入期回收的压力点不属于当前接收器的容量证据。两轮输出与独立原生 P 参考均有差异，保留至后续正确性核验。[自动驻留及 Nsight 聚合](minimax-tp4-b8-vllm-automatic.json)

D/E 的自动 level 0 Nsight 同窗口也已核验。D 没有命名为换入/resolve 的核，E 的通用 smooth 路由仍含这类核，合计约 0.954139 ms/步；它们不能被称为发生了等量 host 换入。这说明全驻留时是否绕过通用路由，须用实际核时间线核查。

**自动策略对照的更正。** MiniMax C 的 TP4 B8 clean 读数为客户端 TPOT 14.05082 ms、569.36180 token/s，但文件 PD connector 无条件设置了 `hisparse_host_import=True`。导入收据中，每 rank 的 4,554,240 / 4,585,320 个历史主 KV 层行只在 host，约占 99.32%。该跑次必须标为 **host 导入诊断**，不能作为低压下原生自动驻留的 Hybrid 基线。C 的原生续写参考与 D 端还存在首个新 token 即分歧的问题，输出一致性未验收。固定卸载 8 层的 D/E 同样只属于消融，不代表自动控制器的低压选择。用户要求的下一轮从全驻留开始，按真实容量压力自动放置/卸载，保留动态状态证据；SLO 尚未校准，本轮自动容量测试不作 SLO 验收。

**同窗口换入路径的诊断值。** Nsight 第 34–64 步均覆盖 4 rank × 31 步，每步先选完整 Graph span 最长的 rank，再取该 rank 相关核时长之和，最后跨步取中位数。B 原生融合换入为 4.5239 ms/步（60 次调用），C 的 resolve + gather 为 0.3717 ms/步（各 60 次调用），D 固定卸载 8 层为 0.3868 ms/步（8 次调用）。C 的两部分分别约为 0.256679 和 0.115009 ms。核被调用不等于有 host miss，零 miss 时 gather 仍可能空执行。尚未计同窗真实 miss 行数、合法块和有效搬运字节，不能解释成相同 payload 下的效率或暴露等待之比。[同口径客户端聚合](minimax-tp4-b8-client-cadence.json) · [核时长审计](minimax-tp4-b8-kernel-audit.json)

**历史跨引擎混杂。** 这批跑次的 SGLang SM80 兼容投影将 MXFP8 Linear 展开为 BF16，vLLM 使用不同的融合投影、Marlin 和归一化路径。最新 SGLang 整模 Marlin 结果见顶部。相同 checkpoint、BF16 KV 和显存比例仍须通过实际内核、KV 池和输出证据核对。跨引擎整步差值无法直接归因于 HiSparse。

**MiniMax TP4 固定 B8 诊断。** A、B、D、E 使用同一顺序的八条真实 agent 输入，长度为 10,982、8,409、8,841、10,036、9,444、10,020、10,267、8,423 token，合计 76,422 token。四轮均使用 GPU 0–3 / NUMA0、HBM 比例 0.94、Top-K 2048 和相同设备物理预算，实际分配有 chunk 舍入。B、D、E 使用 hot 4096。每条返回 512 个新 D token。读数取最慢 rank 的 CUDA 窗口，预热 32 步后统计 256 步。

| 实际跑次 | 配置 | 平均每步 | 输出吞吐 |
| --- | --- | ---: | ---: |
| `minimax4-short-resident-vh6yclvq/A` | A，全驻留 | 19.63334 ms | 407.47005 token/s |
| `minimax4-short-stock-1aen6jzl/B` | B，原生 HiSparse | 27.35993 ms | 292.39839 token/s |
| `minimax4-short-de-5wwwg07s/D` | D，固定卸载 8 层、52 层常驻 | 20.75145 ms | 385.51527 token/s |
| E，smooth 修复后整模复跑 | 固定 level 1，8 层卸载、52 层常驻 | 21.74779 ms | 367.85345 token/s |

A 在这个固定 B8 窗口最快，D 的吞吐比 B 高 31.85%。A 未分配 host KV，活动逻辑容量为 149,504 行。A 每 rank 的主池与索引分别为 4,596,695,040 B 和 2,298,347,520 B，两项之和与 B 相同。A 的 8/8 条续写后缀与 B 一致，独立原生参考尚未验收。D 和 E 各有 8/8 条续写后缀与 B 分歧，且采用关闭 SLO 准入的固定层配置，保留物理容量保护。固定工作量结果只作诊断，正式比较仍需覆盖同预算与延迟门槛下的持续并发和 goodput。[A 汇总](minimax-tp4-b8-A-diagnostic.json) · [B 汇总](minimax-tp4-b8-native-diagnostic.json) · [D 汇总](minimax-tp4-b8-D-diagnostic.json) · [E 汇总](minimax-tp4-b8-E-diagnostic.json)

**E smooth 首地址修复。** 原跑次在 Graph warmup 的 Triton 指针检查处失败。修复在绑定时解析实际受管层，为每个相关 K/V 缓冲区在原物理预算内独立保留首个 VMM chunk，使 Triton 在 resident 路由下也可访问 combined tensor 的首地址。SM80 gate 通过 6 次 Graph replay，前 2 次验证 padding，后 4 次验证存在未映射空洞时同地址的 resident/hot 路由。E 随后完成固定 level 1 的整模复跑。相同主池预算下，首 chunk 占用让活动逻辑容量从 D 的 114,560 行降到 E 的 106,368 行。动态物理重映射、途中切级与完整回填仍待验证。[SM80 回执](smooth-base-sm80-gate.json)

**B/D Nsight 配对。** 第 33–64 步的每个跑次均通过 4 rank × 32 步的覆盖核验。每步先选 forward span 最长的 rank，再对这 32 个 rank-step 取中位数。B/D 的 forward span 分别为 26.630 / 21.084 ms，对应 swap/route 核时长和为 4.525 / 0.385 ms。逐层图展示 rank 内跨步中位数，再取四 rank 中位数。标记覆盖主 sparse attention、merge 和卸载层的 swap/route，span 包含核之间的间隔。投影、index/top-k、FFN 等整层分解仍缺相应标记。这些数值是描述性时间线统计，不能将 B–D 差值归为算子级因果贡献。采集进程的内存节点掩码为 0，记录的匿名内存位于 N0。[B 时间线汇总](minimax-tp4-b8-profile-B.json) · [D 时间线汇总](minimax-tp4-b8-profile-D.json) · [NUMA 采样](minimax-tp4-numa-profile.txt)

![MiniMax TP4 B8 无插桩和逐层诊断](minimax-tp4-b8-diagnostic.png)

[下载矢量 PDF](minimax-tp4-b8-diagnostic.pdf)

vLLM C 的原生 TP4 P 已封存 12 条输入，随后完成 B8 的 host 导入诊断及 Nsight 采集；自动放置基线待修正接收器后重新验收，见本节开头的更正。

**20:30 更新：四卡原生基线已完成，逐层方案修复后重测。** 继续仅用 GPU 0–3 / NUMA0。`minimax4-short-stock-1aen6jzl/B` 在相同固定镜像上完成 8 条独立 agent 请求，输入 8,409–10,982 token、合计 76,422 token；提前 P、TP4、hot 4096、Top-K 2048、HBM 0.94、自动总容量、完整 Graph、overlap 开启。每条获得 512 个新 D token；四个 rank 各记录 513 次 Graph 返回，最后一次为 overlap 尾部调度，不额外计入输出。32 步预热后统计 256 步，最慢 rank CUDA 窗口约 **27.36 ms/步、292.40 token/s**，host 窗口为 292.41 token/s。该轮没有独立原生续写参考，输出一致性仍待验收，也未做 Nsight 配对或重复轮次；仅用于固定 B 的链路与开销观察。

原生 B 每 rank 主池 3,448,504,320 B、索引 3,446,538,240 B，物理热池 112,128 行、逻辑容量 224,256 行、host 容量 224,384 行。`server_info.max_total_num_tokens` 对 HiSparse 表示物理主池，不能直接当作扩展后的逻辑历史上限，否则会错误压低并发。新准入检查分别对待这些容量，缺少证据时不作不可能判断。

两次 D 失败均保留，未混入性能结果：

- `minimax4-fixed1-qRT4h0`：非零 level 1 的整模 Graph 已成功捕获，padding 修复因此获得进一步整模证据；但沿用 TP8 的 24–32 Ki、B8 波次超过 TP4 固定 52 个常驻层的物理容量。只导入 3 个请求，没有 decode。已停下并加入启动后的容量审计。
- `minimax4-short-YOthET`：8 条短请求均通过四 rank × 60 层导入读回，释放整波后被严格实际-B检查挡住。配置只有 miss 先验、没有整步延迟校准，却打开 SLO 准入，冷启动 admission=1；PD 已预分配的 prompt 还会在候选需求中被重复计算。运行未获得计时窗口。

修复按实际已分配行扣除队列中重复需求、补齐传输/暂存队列并去重，空闲时取候选请求的真实长度。固定层诊断显式关闭未校准的 SLO 准入，保留物理容量保护；这不属于 SLO 控制器验收。Linux 固定镜像 71 项测试通过、1 项跳过、18 项子测试通过，D/E 各 61 项源码保护全匹配。新冻结包为 `minimax-tp4-admission-ready-idg_8yds`，D/E 使用同一短波、同一基线和独立新目录重测。SGLang 自有 JIT 缓存也已移至共享磁盘复用，避免每次容器退出都丢失编译结果。

**四卡接收路径准备。** 用户要求继续让出 4–7，仅使用 GPU 0–3 和 NUMA0。新增 TP4→TP4 文件接收变体：主 KV 按同 rank 读取，四 rank 共同确认后整波放行，保留全部 60 层分片校验与读回。TP4 的对照标识与 TP8 区分，禁止导入 TP8 原生 capsule。固定镜像的 29 项相关 CPU 测试、6 项子测试通过；A/B/D/E 四卡命令预演通过，D/E 的 61 项固定源码检查全匹配。首次 CPU 失败仅因远端归档尚未解包成测试需要的目录，保留于 `minimax-tp4-receiver-qrYaP1`；补齐独立测试夹具后在新目录 `minimax-tp4-verify-dhXzvq` 通过，未修改原安装或原归档。

四卡整模验证计划为独立输出 `minimax4-fixed1-qRT4h0`：真实独立 agent B8、24–32 Ki、TP4、完整 CUDA Graph、overlap 开启、HBM 比例 0.94、框架自动总容量、hot 4096、固定卸载 8 层；32 步预热后统计 256 步，总计 512 个新 D token。该轮首先验证 VMM padding 修复和 TP4 接收链，不作为最终低/中/高压力胜负表。层名单借用已冻结 TP8 训练先验，尚未在 TP4 校准；不能将其说成 TP4 最优名单。当前长预填按请求边界收尾，已完成至少 9 条新增输入；GPU 启动及结果以本节后续回执为准。

**19:34–19:39 实际执行。** 新预填正常退出，共完成 11 条，原 24 条计划的剩余部分保留待补。确认 0–3 无进程、显存及利用率均为零后，已启动上述 D 四卡验证。Docker 回执确认设备只有 0–3、CPU `0-31,64-95`、内存节点 `0`；容器内 11 个可观察进程均为 `Mems_allowed_list=0`。启动期间匿名内存约 8.61 GB 位于 N0，约 4.12 MB 已有页位于 N1，原始落点记录保存在本跑次 `numa-loading.json`。当前处于权重加载阶段，不记为 Graph 或 decode 完成。CLI 后续要求显式填写 `--devices`，防止沿用默认八卡。

按用户更新，输出一致性差异保留原始证据、后续验收，当前先推进关键性能指标。不能把 token 分歧直接当作任务精度下降，也不能将存在分歧的测量称为已验证无损收益。最终主表比较同硬件、预算、请求分布和延迟要求下，各方案调优并发后的持续吞吐；同 B 读数只是辅助开销观察。

MiniMax 的同 TP8 预填工件已用于八请求纯 decode。A 全驻留与 B 原生 HiSparse 都完成实际续写、八 rank 的 KV 读回和计时窗口。下表仅是 B8、24–32 Ki、固定输出、overlap 开启、CUDA Graph 的单次诊断窗口：舍弃前 32 步，统计其后 256 步。A 由保留的原始事件记录重建，B 由新 runner 导出；两者输出一致性均待验收，未做重复轮次或 Nsight 配对，不作为最终胜负表。

| 诊断读数 | A 全驻留 | B 原生 HiSparse |
| --- | ---: | ---: |
| 最慢 rank CUDA 窗口平均每步 | 约 16.86 ms | 约 31.83 ms |
| 对应输出吞吐 | 474.63 token/s | 251.33 token/s |
| rank 0 分配的主 KV + 索引 | 约 39.71 GB | 约 39.71 GB |
| 框架逻辑容量 | 861,568 行 | 1,292,288 行 |

这里已经出现“同 B 较慢、可容纳逻辑历史更多”这两个不同维度，不能仅由这两个吞吐值判断 HiSparse 整体收益。逻辑行数也不是已经测得的最大持续并发。

D/E 上一轮在模型加载前被文件接收器的源码保护检查挡住：同 TP8 接收器是新变体，但 runtime 只登记了旧 TP4 接收器散列。现已显式登记并测试新变体，没有取消保护检查。19 项相关 CPU 测试通过；新输出目录 `minimax8-performance-tp8receiver-3QAv9z` 已通过真实镜像的 CPU 安装核查。D 随后完成权重加载和 level 0 图预捕获，但 level 1 遇到 CUDA 非法访存，尚无 D/E 性能结果。源码审查发现 dummy/padding 的换入槽 `-1` 被 attention 核取模成末行，而最小 VMM 映射没有覆盖末行；修复仍待 GPU 验证。19:00 用户要求让出 GPU 4–7，已停止自有八卡容器，E 在启动阶段中止。后续只用 0–3 并绑定 NUMA 0，所有失败与中止输出保留。

**19:14 修复与四卡准备更新。** padding 槽改为读取已映射的第 0 行，合法槽保持不变，改动在原 attention 核内部，不新增逐层 kernel launch。A100 GPU 0 的实际验证使用只映射前 8,192 行、声明 16,384 行的 VMM KV，包含 `-1` padding，并在两次 Graph replay 之间改变真实槽号；与合法逻辑行查询的参考输出逐值一致。回执在私有 `minimax-padding-gate-retry-4YFUa2/gpu.json`，补丁 SHA256 为 `e6cdcd9e06b810f75f09f968289a6b76d6a44dea08e3125cd5af0862339b5b20`。Windows 相关测试 19 通过、2 跳过；Linux 镜像中的 7 项相关测试全部通过，已登记的 61 个源码保护项均核对通过。新跑次 A/B/D/E 一律应用相同补丁并记录源码散列，原安装保持只读。**整模型 level 1 和多 level 图仍待重跑，不把单核检查当作完成验收。**

四卡预填容器 `minimax-prefill-03-tp4-long-more-F9UtsQ` 已启动，从原候选中排除已完成 11 条，另选两桶各 12 条独立输入，共 24 条，实际长 53,573–126,640 token。设备限于 0–3，cgroup 核验 CPU `0-31,64-95`、内存节点 `0`；19:14 仍在加载权重，尚未记为完成。这是后续长上下文 decode 的输入准备，不是性能跑次。

DeepSeek-V4-Flash 原版权重已经在 TP8 实际加载，约 20.12 GiB/卡。49,441 token 的真实 agent 输入已完成预填和原生续写，缓存工件已保存；后续 resident D 也产生 512 个新 token。CPU 重分析已从真实工件核验：八 rank 各排除 2 条启动记录，目标请求各 512 个纯 D 步，其中 511 个 Graph 步，舍弃前 32 步后各 480 步全部为 Graph。导入读回成功，续写第 7 个 D token 首次分歧，输出一致性仍待验收。重分析只修正证据统计，不是重跑、性能计时或 Hybrid 对照。回执位于私有 `v4-saved-reanalysis-eFXQ6Y/resident-reanalysis.json`。GLM-5.1 的 SM80 索引读写与 BF16 Q 路径已通过实际 A100 和三次 Graph replay 算子测试；18:52 权重下载已校验 61/81 分片，整模型尚未运行。

| 实验 | 已核实的观测 | 能回答的问题 |
| --- | --- | --- |
| PR 的 CUDA 单卡检查 | A100 上完成四种 VMM 状态、三种路由和两类搬运检查，进程正常退出。[组件回执](qualification.json) | 设备代码在 SM80 上能运行并通过本检查覆盖的数据校验。 |
| MiniMax 提前 prefill | 私有共享盘有 3 请求和 8 请求两套已校验工件。每份请求均核对四个 rank、全部 60 层、索引、副本一致性和续写首 token。 | 八卡 decode 可以读取保存的 TP4 结果。 |
| 原生 SGLang 的首次 B8 导入 | 共得到 64 个导入回执。旧波次接收器在放行前拒绝了请求。它将单元素 token 容器与 Python list 整体比较。已接入按长度与 token 值核对、分别报告各项失败的修正。旧日志未分项记录当次失败。 | 该轮没有合格的 decode 性能值。B8 的固定八输出是图与数值资格检查。 |
| 修正后的原生 SGLang 虚拟 PD，B8 | 真实 TP4 prefill 的八条请求从盘导入 TP8，每个请求在八个 rank 读回成功。八个 rank 均执行了七步满 B8 的完整 CUDA Graph，共 56 次 replay，进程正常退出。[实际回执](minimax-stock-pd-b8-r3.json) | 验证八张 A100 可专用于这批请求的 decode。该短窗用于验证导入，尚未测最大可持续并发。 |
| 11 月 27 日 vLLM r29 复核 | TP8 启用 Hybrid 热池，热集 4096，8 个 rank 捕图成功，201 输入 token、4 输出 token，HTTP 200。 | 验证适配版能返回模型输出。输入短于热池，无法由该请求推断自然 miss 代价。 |
| 正式压力点准备 | 8K–12K、12K–16K、24K–32K 和 32K–64K 四个区间分别有 81、47、103 和 77 条留出 agent 请求。首个服务点设置 B64、最大输出 1024、自然 EOS、full decode graph 桶 1/2/4/8/16/32/64。 | 逐请求测 TTFT、TPOT，按实际生成量算吞吐，另在无 prefill 的窗口核对实际并发和 Graph。 |
| GLM-5.1、DeepSeek-V4-Flash 的 vLLM SM80 适配 | 在 A100 GPU 0 上校验试验容器实际导入的四个模块。GLM BF16 split-KV、V4 打包缓存各完成一次改物理槽号后的数值与 CUDA Graph 回放检查。[实机算子回执](vllm-sm80-consumers.json) | 验证了两条实际读缓存路径可运行。整模型权重加载、端到端选集/输出及多请求 P→D 仍须分别验收。 |

11 月 29 日下午为同学让出 GPU 4–7 时，旧口径的 SGLang TP8 合部署复跑停在图捕获阶段。该轮没有服务性能数据。四卡工作转为提前生成留出集的 MiniMax 主 KV、索引和边界 token；这项预填的调度和耗时均不进入正式 decode 对比。

11 月 29 日 16:07，绑定 NUMA 0 的 MiniMax TP4 生产容器正常退出，完成 96 条独立真实 agent 输入的 KV 导出。8–12 Ki 共 32 条，实长 8,409–12,191 token，工件 57,296,068,894 字节。24–32 Ki 共 64 条，实长 24,695–29,368 token，工件 328,210,879,440 字节。已从后一桶冻结 32 条输入，SGLang 文件接收与 vLLM 原生预填按相同 token 序列及顺序运行，实际长度 24,931–29,054。该 B32 为输入准备量，最终可持续并发由实机准入和稳态窗口确认。

另有 96 条不同来源的 Open-SWE 长请求已按三个模型各自的原生模板编码。下表统计同一批真实边界在各分词器下落入目标长度桶的数量。每条都保留了工具定义、输入散列和排除原因。这里没有完成对应的八卡 decode 性能对比。

| 长度范围（token） | MiniMax | GLM-5.1 | DeepSeek-V4-Flash |
| --- | ---: | ---: | ---: |
| 49,152–65,535 | 48 | 45 | 37 |
| 98,304–131,071 | 48 | 41 | 32 |
| 落在指定桶以外 | 0 | 10 | 27 |

MiniMax 已进一步完成其中 11 条超长请求的 SGLang TP4 预填。6 条为 57,088–64,111 token，5 条为 106,806–126,348 token。四卡在请求边界退出，工件保留在私有共享盘。SGLang 的 A/B/D/E 已分别对 B1、B8、B32 生成启动计划，四臂在每档取得相同输入标识，D/E 取得相同的配对配置标识。

**vLLM 四卡导出发现了影响对照正确性的问题。** 16:49 前，r29 已加载 MiniMax，运行 CUDA Graph，并从首条真实请求导出四个 rank 的全部 60 层。L0、L30、L59 的主 KV 在四个 rank 各有四种不同散列，L0 索引在四个 rank 相同。引擎同时报告所有 rank 使用一个 16 GiB 共享 host 池，当前文件导入器在共享池上只由 rank 0 写主 KV。该布局无法在同一组 host 槽保存四份不同的 KV。第一条请求的独立边界续写也未通过精确匹配，完成认证的 vLLM 输入为 0。两个现象的因果关系待验证。已保留导出和失败记录；该轮不计性能。

**17 时后的正确性验证。**

| 路径 | 真实观测 | 判断 |
| --- | --- | --- |
| MiniMax SGLang，TP4 提前 P → 全驻留 TP8 D，24–32 Ki、B8 | 8 个请求各取得 512 个新 D token，8 rank × 60 层导入读回通过。与常规 TP8 原始 prompt 续写相比，P 首 token 都一致。8 条按提交顺序首次分歧出现在新 D token 5、33、1、1、45、82、13、45（从 1 计数） | 正确性门停在逐 token 对照。该轮不进入性能表。已启动从同一次 TP8 原生前向保存每个 rank 的历史并取得独立续写，再用同 rank 数据恢复的验证 |
| MiniMax vLLM r29，TP4 B2 原始 prompt 重复 | 4 个不同 KV head 各自拥有物理 host 池，总实际分配 7,140,802,560 B。相同原始 prompt 再次请求时，第一条被检查的输出从第一个 token 开始不同 | 四个 head 的 host 分配已获实机证明。重复输出与 D 恢复正确性分别核验，本轮产物不作正式性能基线 |
| GLM-5.1 的 SGLang SM80 算子 | 初次 GPU 测试在宽 100、页长 64 的 paged index 中有 28/200 个 logits 不符。末页写出越过当前行的 100 列边界；给最后一页的 store 加列界限后，同一 A100 测例通过，改动页表与选集后 CUDA Graph replay 同样通过 | 覆盖该算子测试中的 index、MLA、量化与图重放。整模型 P/D 仍待验证 |
| DeepSeek-V4-Flash 原版权重 | 固定 r29 容器在 CPU 上核对 46 个权重分片的大小、模型元文件及 69,187 个索引项。主干 43 层，21 个 C4、20 个 C128、2 个仅 SWA。另有已保存的 A100 C4 单算子图测试 | 这次 CPU 检查未重新读取全部权重字节，亦未加载整模型。整模图及恢复续写另验 |

同 TP8 的后续验证已完成 P 阶段。8 条请求各有原生的 512 个 D token 参考，工件保留八个 rank 独立生成的主 K、V 及索引。原先紧接 P 启动 A 时，旧监听端口尚未释放；保留工件并改用各臂独立端口启动纯 D，无需重做 P。

在同 TP8 数据上，A 的 8 条请求均完成 512 个新 D token，主 KV 和索引按原 rank、原层读回通过。与普通原生续写相比，首个分歧分别在新 D token 33、267、16、24、62、108、84、13，八条均未达到整段精确一致。普通服务允许已预填的请求先 decode，其间其余请求仍在 prefill；纯 D 从第一步就是 B8。为检验批量和调度是否影响比较，已启动另一组原生参考，使 8 条请求保留原 KV、等到全部完成预填后一起进入 B8 decode。此前结果只作正确性诊断。

该 B64 服务点的压力轨迹为 1 个预热请求后以每秒 10 个请求发送剩余 80 个请求。记录自然结束、达到长度上限及失败的数量。每个引擎在本地生成和使用自己的 KV。干净服务轮包含真实 prefill 与排队，decode 专项指标须另取干净 decode 窗口或独立 PD 运行，插桩轮用于解释差异。

原生 B8 的 47,360 物理行来自旧接收器的短正确性配额。高压启动器移除了这个参数，按引擎实际分配、主机预算和实测在跑请求数报告容量。旧 r29 的单请求图桶已替换。不同引擎的显存比例参数都设为 0.94，实际显存与 host 池字节仍需独立采集后才能判定等预算。

## 已完成的 MiniMax 合部署基线

vLLM 的 SM80 适配版在一套 TP8 服务内完成 prefill 和 decode。1 条独立请求预热后，80 条留出 agent 请求以每秒 10 条进入队列。输入为 8,245–12,191 token，Top-K 为 2,048，热集为 4,096，允许自然 EOS，输出上限为 1,024 token。服务端按 16 GiB host、42.9 GiB GPU 索引与驻留和热 KV 共享池报告容量。[脱敏计数与测量窗口](minimax-vllm-r2.json)

| 实际输出 | 完成情况 | 日志采样最高在跑数 | 服务吞吐 | 客户端 TTFT p50 / p95 | 客户端 TPOT p50 / p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 48,538 token | 51 条自然结束，29 条达到长度上限，0 条失败 | 61 | 338.35 输出 token/s | 54.04 / 100.74 s | 115.42 / 347.95 ms |

后续 TP4 导出验证发现 MiniMax 各逻辑 KV head 的内容不同，旧共享 host 布局尚未通过 host-only 历史行的正确性核验。上表保留为历史服务读数，暂不纳入正式五臂比较。

在预先设置的 TTFT ≤5 s、TPOT ≤50 ms 且自然结束的联合条件下，80 条中有 0 条达标。此处计时包含排队和服务端 prefill。逐卡 NVML 在已采样时段均最高为 77,007 MiB。SGLang 的第一轮配对启动在安装调度钩子时退出，尚未接受请求。固定 SGLang 的原生阶段计时装饰器触发了补丁的保护检查。修正后的真实包装器已在相同镜像通过 CPU 安装。

## 可以直接引用的既有对照

同一个 SGLang 引擎、MiniMax 权重、TP8、BF16 KV、HBM 比例 0.84、CUDA Graph、32 条 16–32 Ki 真实输入，每条固定生成 512 token。两臂均有 476 个连续满 B32 解码步。

| 该次测量 | 原生全层 HiSparse | 冻结卸载 40 层 | 相对变化 |
| --- | ---: | ---: | ---: |
| 稳态输出 token/s | 408.35 | 543.87 | +33.19% |
| 稳态 TPOT p50 | 78.13 ms | 58.64 ms | −24.94% |
| 稳态 TPOT p95 | 78.14 ms | 58.66 ms | −24.93% |

冻结名单关闭跨层共享池。该测量支持固定逐层卸载对 SGLang 原生基线的收益。与上表的 vLLM 服务轮在长度、并发、EOS 和计时边界上均有差别。评估当前动态 PR 需完成同口径的配对服务轮，评估虚拟 PD 则要核对两端的 KV 导入、逐 token 续写、实际批大小和纯 decode 测窗。[原始受控实验](https://github.com/6Mikao9/request-layer-aware-hisparse/blob/299639e5da4ae824dc27d0370d637c3101e22ce2/results/a100-hisparse-profiling-20261125/issue3/b32-fixed-work/README.md)

## 长 prefill 是否掩盖 HiSparse 系列的 decode 收益

这项假设覆盖 SGLang 原生 HiSparse、vLLM Hybrid HiSparse 和本 PR 的逐层卸载。各引擎分别加上本引擎关闭 HiSparse、相同稀疏 attention 的全驻留对照。在合部署与提前 prefill 两种部署下，分别计算相对本引擎全驻留的提升。另列同引擎 per-layer 相对原生 HiSparse 的增量，以及符合相同资源约束时 per-layer 与 vLLM Hybrid 的绝对性能。

**现有数据。** 11 月 20 日的 L20 原生 HiSparse 已在 32K、64K、128K 桶观察到实际 B10、B5、B2，12K/16K 桶为 B21/B17。11 月 22 日 A100 原生 HiSparse 留出集在 8–16、16–32、32–64 Ki 桶分别观察到 B64、B53、B43。更长一桶只提供了一条请求。这些都是有效窗口中的实际 batch。两台机器的预算、请求和批量不同，均未在同一硬件上只切换 prefill 部署方式，不能从两组数计算 PD 收益。

**固定热区以外的容量约束。** 在已核验的 MiniMax TP8 BF16 布局下，每个 rank 的 60 层主 KV 合计每历史 token 30,720 B，固定 4,096 行的主热区净数据约 120 MiB/请求/rank。若每个历史 token 的主 KV 全量占用一个 16 GiB/rank 的 host 池，32、64、128 Ki 等长请求只按主 KV 数据计算分别最多约容纳 17、8、4 条。这个估算未扣页舍入、输出增长或其他占用，亦不表示 r29 对所有状态均采用相同物理预留。decode 还需计入按 token 增长的 GPU 索引、Hybrid 仍然常驻的页、逐层方案中保持常驻的层。chunked prefill 也会影响峰值。[HiSparse 原文](https://arxiv.org/abs/2608.07009) · [vLLM Hybrid 结构](https://docs.vllm.ai/en/latest/design/hisparse/)

**配对方法。** 每个长度桶使用相同的真实 token 序列、权重、TP8、图和输出规则。在每个引擎内只切换 KV 驻留策略和是否提前 prefill。合部署轮保留正常 chunked prefill，并从该轮另取无 prefill 的稳态 decode 窗口，与提前 prefill、八卡专做 decode 的轮次比较。同 B 比较稳态 TPOT，同预算分别测各臂最大可持续实际 B 及其吞吐。记录八 rank 每步实际 B、各池物理页/字节、队列、抢占、准入失败原因、P 峰值和 D 峰值。若 16 GiB 的 host 池先满，再用依据可用锁页内存确定的较大共同 host 预算成对复验。工件齐备且确定不重算 prompt 后再计时。跨引擎对比同时报告各自相对全驻留的比值。全驻留仅在较低 B 可行时报告其容量边界，无法执行的点保留为不可行，不计算该点速度比。


## 历史额度暂停记录（已恢复）

Codex 余量达到用户指定的 3% 停止阈值。新 D24 `index_vmm` 尝试已在权重加载阶段停止并保留目录 `minimax4-marlin-indexvmm24-qos5x_v_`，未产生 decode 性能结果；E 尚未启动。固定镜像 CPU 复核 47 通过、1 跳过，两个单卡 Graph 门槛通过。恢复时必须使用新输出目录，完成同 B24 全模型验证后再更新切换点和加速结论。

随后用户明确要求继续优化；已在新目录完成 B24 D/E、B32 D/E 和原生 B32，结果见本页开头。上述段落仅保留旧尝试当时的状态，不代表当前工作仍暂停。
