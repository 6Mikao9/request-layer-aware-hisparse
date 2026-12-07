# MiniMax 开放环解码：12 月 1 日诊断

目标曲线包含全驻留 A、自动逐层 D、随机逐层 R。横轴为计划请求到达率，纵轴为排除 warmup/drain 后的稳态客户端 decode tokens/s。当前没有已完成的三臂稳态曲线；D-v7 在 1.5 req/s 下积压，不能充当稳态结果。

12月1日追加了正式A/D/R点的同等级绘图核验：从原始到达、服务端清空和八rank日志重算正式窗口，不只读取已生成摘要；测量边界、排空、Graph证据或过载判定不一致时拒绝纳入。独立A扫描仍不得混入不同历史的D/R配对。此改动已通过本地CPU测试，未新增GPU跑次；三臂图仍需取得真正混合驻留且历史一致的正式点。

当前已完成八 rank 的真实导入 Nsight 诊断：[图和中文解读](arrival-import-profile-v2-zh.md) · [PNG](arrival-import-profile-v2.png) · [PDF](arrival-import-profile-v2.pdf)。这是早期排空阶段的数据。D-v11 于北京时间 05:24 启动、05:54 退出；后台 CPU 主 KV 恢复通过实机资格，但发压连接上限造成缺发，正式点无效，尚无三方稳态结果。

## D-v12：全部预热保持全驻留，没有选层测量窗口

[聚合证据](arrival-clean-v12-diagnostic.json)。北京时间 06:50 正常退出，无 OOM。1.6、1.75、2 req/s 的 360 秒预热分别完成并排空 576、630、720 条请求，三个点的所有 rank 均保持 T0，末尾活跃 batch 约 30–32。正式窗口按预声明门槛跳过，`steady_tokens_s=null`；不能补算成选层收益。排队增长但仍不卸载的原因尚待诊断，单凭队列长度不能断言是吞吐保护器或耗时拟合出错。

北京时间约 06:10 启动，独立容器 `minimax-tp8-arrival-d-v12-cadence`。源码清单 SHA256：`eca5bec9f170152f92e73c1ff327d3db4fc83b90509da323084a621b70520b7c`。固定镜像 251 项测试、46 个 subtest 通过，1 项跳过。上一轮的 256 HTTP worker 上限改为 1024，足以覆盖最大计划的 960 条请求；启动前验证了 8192 个文件描述符额度和 PID 余量。记录发送滞后和按时间分箱的原生接收量，集中补发不能通过有效负载判定。

预声明 1.6/1.75/2 req/s，warmup 360 秒、测量 120 秒、drain 最多 600 秒。TP8、GPU KV 预算、异步 CPU 主 KV 复制与 D-v11 相同。没有修改选层策略来强行制造混合状态。后续正式 A/D/R 对照仍须使用相同设置和负载历史；吞吐、过载、切换中的无效窗口分别报告。

## A-v13：独立全驻留容量扫描（已完成）

北京时间 06:53 启动 `minimax-tp8-arrival-a-v13-capacity`。源码清单 SHA256 `9b6080bdffbfcdf71e7b1340d58fc7290563be7f13e8a08844bdc0b75a327008`，固定镜像 183 项 arrival 定向测试通过。原生全驻留、TP8、Graph、overlap、同一 16 源真实长请求、每卡 KV 预算 43,352,326,144 B；速率 1.6/1.75/2 req/s，预热 360 秒、测量 120 秒、排空最多 600 秒。1024 个 HTTP worker，记录计划/实发/原生实收节奏。

这是显式 `independent_resident_capacity` 扫描，未改生产运行时。A 完整执行各点测窗，D-v12 曾跳过这些测窗，两者后续负载历史不同；因此 A 独立出图，不与 D-v12 计算配对加速。绘图拒绝将该模式混入同历史三臂胜负表。

[聚合与核验](fully-resident-capacity-v13.json) · [图 PNG](fully-resident-capacity-v13.png) · [图 PDF](fully-resident-capacity-v13.pdf)。UTC 23:39:25 正常结束，无 OOM；随后核验八卡均 0 MiB、0% 且无计算进程。

| 发压率（req/s） | 正式窗口观测输出（tokens/s） | 整点完成并排空 | 判定 |
| --- | ---: | ---: | --- |
| 1.6 | 791.64 | 768/768 | 持续积压，过载 |
| 1.75 | 788.59 | 840/840 | 持续积压，过载 |
| 2.0 | 787.75 | 960/960 | 持续积压，过载 |

三个测窗均用原始到达、SSE 输出、排空及八 rank Graph/overlap 记录独立重算通过。共 2,568 次负载请求来自固定 16 个真实源，另有 16 次资格请求；不能当作 2,568 个独立来源。所有 `steady_tokens_s=null`。图只为合格稳态点连线，过载点单独标记；不会把独立 A 点与未完成的 D/R 配成胜负结果。每 rank 的固定 profile 预算为 43,352,326,144 B，框架实际解出的逻辑容量为 940,800 token，原生请求上限 64；固定预算不等于不同池布局的物理实际占用逐字节相同。

### A-v13 有限测窗的输出持平性

三个 120 秒测窗均通过 12×10 秒持平检验。各点的最大单箱偏差分别为 0.89%、7.15%、4.14%，首末各 30 秒的均值差分别为全窗均值的 0.26%、1.03%、1.35%。同一测窗内，原生实收分别超过完成数 7、25、55 条。结果支持过载下的有限测窗输出平台，原有过载判定及 `steady_tokens_s=null` 保持。 [聚合数据](fully-resident-output-flatness-v2.json) · [PNG](fully-resident-output-flatness-v2.png) · [PDF](fully-resident-output-flatness-v2.pdf) · [绘图脚本](plot_resident_output_flatness.py)

离线补查了原始八 rank 的解码直方图：三个测窗内部完整 flush 区间分别覆盖每 rank **2,972、2,956、2,956 步**，全部为真实 B32、Graph B32、原生 overlap，padding 为零。以 rank 0 为例，首个完整区间至最后一次完整 flush 的范围分别为测窗内 0.026–119.953 s、0.207–119.962 s、0.104–119.885 s；跨边界 flush 整体排除，不按比例拆分步数。rank 0 所有测窗内调度样本也均为活跃 32 条。队列样本范围为 18–25、71–96、160–215 条。[实际执行聚合](fully-resident-execution-v13.json) · [补充设置后的图](fully-resident-output-execution-v3.png) · [PDF](fully-resident-output-execution-v3.pdf)

这排除了已覆盖区间内“实际 batch 较小或 Graph padding 导致吞吐偏低”的解释。它没有测 GPU 每步时间，不能用 flush 间隔冒充 GPU 计时。此开放环持续恢复新请求，与固定 B32 波先恢复后解码不同；约 789 tokens/s 与固定波约 935 tokens/s 的差值仍不能分摊到导入、同步或算子。原始记录已保留，无需为这项核查重跑 GPU。

### v4 Nsight 离线补分析

[八 rank 聚合](arrival-import-profile-v4.json) 来自 D-profile-v4 预检拒绝后的排空片段，**不是 A-v13 测窗，也不是 clean 吞吐**。按每 rank 原始 staging 回执中的 PID 对应 SQLite 进程，裁去两端各 0.5 s 后分析 9.026 s。每 rank 有 202 个完整 Graph 和 10 个完整异步导入 commit。

各 rank 的 Graph GPU span 中位数为 **35.204–35.341 ms**；每次导入 commit 的主机范围中位数为 **59.265–60.898 ms**，其中 CUDA event 等待的中位数为 **23.861–29.132 ms**。后台 CPU 主 KV 复制另有独立范围，不能与 scheduler commit 相加。Graph 与导入可以重叠，主机连续两次 Graph API 之间的空档也包含 GPU 正在运行的时间，因此这些值不能相加解释一步、也不能直接视为可消除的等待。下一项有价值的优化验证应测完整时间线上的重叠和暴露间隙。

新增执行聚合及持平性测试共 7 项通过；在固定镜像的无 GPU 容器中读取旧数据完成本次分析。首次离线命令的 entrypoint 类型不匹配，失败目录保留；修正后退出码 0，没有重跑模型。

### D-v12 队列定位与下一次诊断

[归档队列聚合](arrival-clean-v12-queue-audit.json)覆盖整轮（包含资格和排空），不是稳态窗口。队列超过 20 的 2,973 个样本中，活跃 batch 为 30–32；积压主要在原生 preallocation（平均 63.13 条、最大 140 条），transfer 最多 2 条、held fill 最多 1 条。rank 0 的 96 次已提交容量调整全为 T0，admission cap 为 32–34。已提交调整的日志不包含全部拒绝/hold 决策，不能据此确认吞吐保护器是否错误拒绝卸载。

诊断 v4 于 UTC 23:41:04 在八卡均空闲、源哈希和 NUMA 余量核验后启动；容器 `minimax-tp8-arrival-profile-v4`，源码清单 SHA256 `36d6d75fba39f2011c54edf5d0a9552c4bd0644789858e0151e5878ebb2e4579`，固定镜像 19 项定向测试通过。沿用原策略及导入设置（quota=2），单点 2 req/s、60 秒预热、120 秒测窗、最多 600 秒排空；只用于解释控制器，不纳入 clean 曲线。

探针记录同一 tick 的实际 cap、busy 分项、去重队列、耗时拟合和原生候选/guard 结果，不重复运行控制器。另记录原生 host tick 时间、上一批 B/level 与样本消费边界，用于核对拟合标签。未知字段记为 null。逐 tick 写日志会增加观测开销，host tick 区间不是 Graph GPU 耗时。原预检拒绝时，Nsight 会记录其后的排空片段，必须保留该阶段标签。v3 仅做过 CPU 准备，未运行 GPU，保留为先前冻结版本。

### v4 实测诊断：吞吐保护器明确拒绝卸载

[聚合诊断](arrival-controller-profile-v4.json)。UTC 23:55:12 正常结束、无 OOM；120 条发压请求全部完成并排空，八卡随后均 0 MiB/0%、无计算进程。最后 10 秒预热窗口有 241 次 host tick、31 次控制决策；31 次都处于压力状态，busy 为 0，31 次 guard 都把更高 level 的候选改回 level 0。等待请求为 18–22 条，零截距拟合比例为 0。排除了这段窗口中“没看到队列”“busy 一直阻塞”和“零截距使 guard 永远拒绝”这几个具体假设；不能据此证明成本预测正确。

一条实际决策的底座拟合为 `29.579 + 0.3521 × B` ms。T0 候选 B33 预测 801.03 tokens/s；首组 8 层卸载后 B35，预测新增 1.9623 ms，吞吐 797.93 tokens/s。要超过 T0 的 2% 保护门槛，新增开销须严格小于约 0.9359 ms，当前预测需降低约 52.3% 才会满足。这是控制模型的算术，不是卸载的实测增量或收益。

现有 TP8 B48 的 16–32 Ki 原生融合换入记录、B1 微测和新请求导入 profile 都不能直接证明本次 B35、这 8 层的暴露步时增量被高估。后续先校准同请求长度、同层组、同 TP、同 Graph/overlap 下的增量，保持 guard 和 min_gain，不为得到混合状态强改预测。原始 192,601,156 B Nsight 报告保留在私有工作区；捕获的是预检拒绝后的 drain，不能当作 clean 稳态吞吐。SQLite 已核验捕获时长 10.105725194 秒、覆盖全部八个 GPU；捕获结束 API 曾阻塞约 93 秒，这段主机停止/导出开销不是 GPU decode 用时。

## D-v11：后台恢复资格通过，发压不完整，性能点无效

[聚合证据](arrival-clean-v11-diagnostic.json)。1.5 req/s 的 270 条预热请求全部完成，但预检仍为全驻留 T0，因此没有进入正式选层窗口。2 req/s 计划 600 条，客户端 256 个并发 worker 用满，最后 8 条未发出；已发出的 592 条全部完成。120 秒正式窗口观测到 540.1 tokens/s，但队列持续增长、卸载状态仍在变化，`steady_tokens_s=null`。2.5 req/s 未运行。不得据此计算选层加速或三臂胜负。

容器退出码 1、未发生 OOM。05:57 已核验全部八卡无计算进程、0 MiB/0%；失败目录和旧源码完整保留。下一轮先修复发压容量和实际到达节奏校验，再使用更长的预声明预热。全驻留 A 与随机 R 必须回放相同负载历史；过载点单独标记，不能连接为稳态曲线。

默认关闭的 `--async-cpu-main` 只让已完成原生分配的请求在后台写 CPU 主 K/V。每 rank 单个复制 worker、最多四个未提交请求；各 rank 固定处理同一原生队列前缀。准备完成后才允许原生传输状态进入 Success，随后保留原生 MIN 投票、GPU 索引恢复、VMM 行保护、CUDA event 和八 rank commit。普通释放、延迟释放和 HiSparse `request_finished` 都先停止或等待该请求的后台写入，防止 slot 复用后仍被旧请求污染。

这是虚拟 PD 导入优化，不是低 miss 选层收益。A 保留原生全驻留 GPU 恢复路径，A/D/R 的回执都绑定同一异步开关和其他导入设置。异步 commit 的恢复区间不包含先前的后台 CPU 复制，因此使用独立诊断范围；旧 Nsight 汇总器遇到它会拒绝套用同步 `whole_restore` 口径。

- 本机 91 项定向测试通过；固定镜像 212 项测试及 46 个 subtest 通过、1 项跳过。固定镜像实查调度线程和 executor 的 intraop 均为 1，NUMA/CPU affinity 将在真实 worker 再记录。
- 清单 SHA256：`1401d227ece8b5f4f4b17015c6a5bac222157b797841ac0cf36e84ab2a09a392`。
- 新目录 `D-v11`，容器 `minimax-tp8-arrival-d-v11-async`；TP8、Graph、overlap、同一真实源、每 rank GPU KV 预算 43,352,326,144 B。
- 预先声明 1.5/2/2.5 req/s，warmup 180 秒、正式窗口 120 秒、排空最多 600 秒。保留原预检：T0 不进入选层胜负表，不把持续积压或切换期当稳态。不从以前的过载读数直接计算改动收益。
- 实际启动前八卡均 0 MiB/0%、无计算进程或外部启动；NUMA 0/1 可用预算为 342.54/341.21 GiB，每节点要求 254.01 GiB。此处为启动门槛。05:42 已实查 16 源逐字节恢复资格通过，全部八 rank 的真实 Graph/overlap 通过，进入 1.5 req/s 预热。严格同前缀数值资格与稳态性能仍未完成。

## D-v10 无插桩结果

[完整聚合](arrival-clean-v10-diagnostic.json)，SHA256 `d56c4d73275586cd3246b11240672bc1ac503911b45703923ff4e8dbf32873de`。16 个真实源的逐字节恢复资格、全部八 rank 的 CUDA Graph 与原生 overlap 均通过。CPU 主 KV 有序区间复制确实触发，观察到的计数无 scatter 回退。严格同前缀数值资格仍未解决，以下属于性能诊断。

| 计划/实收到达率 | 120 秒窗口观测输出 | 完成请求率 | 整次 offer 排空 | 判定 |
| --- | ---: | ---: | --- | --- |
| 1.5 req/s | 466.56 tokens/s | 0.925 req/s | 360/360，完整排空 | 队列增长，卸载层数变化；非稳态 |
| 1.75 req/s | 429.88 tokens/s | 0.850 req/s | 180 秒期限内仅 317/420 | 48 层卸载状态稳定，但持续积压、排空失败 |
| 2 req/s | 未运行 | — | — | 前点失败后不继续 |

两点 `steady_tokens_s` 都为空，不能当作稳态曲线、选层收益或无损推理结论。容器退出码 1，`OOMKilled=false`；已复核八卡均无计算进程、0 MiB/0%。失败与原始数据均保留。

排空只清请求队列，不重置 controller 的层状态、迟滞、耗时拟合及分配器。因此后续 A/R 若比较从中途开始的速率，必须回放相同完整负载历史，或三臂各自从相同的新启动协议测单点。新增的历史回执入口只通过 CPU 测试，本轮没有合格末点，未生成可启动 A/R 的回执。

## 后续候选：区分新请求导入与 decode miss 换入

已完成独立 A100 小测：[原始计时与聚合](resident-ingress-quota-v1.json)。单 GPU、NUMA 0、28K 行、BF16 K/V、128 维、16 段打乱的页区间和 96 行尾页，pinned host 与 GPU 池各约 0.93 GB。所有变体通过逐字节目标、未选层和保护行校验，然后运行三轮 ABBA/BAAB。这里无模型、无 TP、无并发 decode；计时为 staging stream 的 CUDA event 区间，包含发射间隙。

| 常驻层数 | 原生逐层 quota=2 | 逐层 quota=8 | 配对速度比 | 同 quota=2 合并层调用 |
| --- | ---: | ---: | ---: | ---: |
| 28 | 45.04 ms | 16.26 ms | 2.77× | 42.81 ms（其配对原生为 43.15 ms） |
| 36 | 55.59 ms | 20.87 ms | 2.66× | 60.91 ms（其配对原生为 55.46 ms） |

增加 block quota 的合成收益明确，单独合并层调用没有稳定收益。先保留 quota=8 作为 PD 新请求驻留 KV 导入候选；不改变 decode miss 换入核，也不据此声称端到端加速。A-v13 仍使用原配置，正式对照须另行冻结候选并检查与 Graph 的资源争用。

后续真实 A100 单卡正确性门槛也已通过：使用生产 `MHALayers` 与 `ElasticKV.fill_request`，分别测试 quota 2/8/16、两次复用同一 slot、不同层偏移、非连续页和 96 行尾页。独立 CPU oracle 校验全部目标字节、未选层、保护行和 host 源未变化。消费流在等待 staging event 后回放 CUDA Graph，通过观察副本验证依赖顺序。仅分配约 3 MiB pinned host 和 6 MiB GPU 缓冲，容器 `minimax-resident-ingress-gate-v2` 正常退出。此项仍是合成数据的传输/事件正确性，不含真实模型或 TP；不是整模性能资格。

候选开关 `resident_ingress_block_quota` 默认 2、可选 8/16，仅影响 MiniMax PD 新请求的驻留主 KV 导入；默认配置摘要保持兼容。配对生成器与随机对照继承同一 quota，并绑定摘要。下一诊断 D-profile-v4 保持 quota=2，先解释原有 T0 行为，未混入该优化。

固定版本 `e7399a46` 的 `transfer_kv_per_layer` 和 `transfer_kv_all_layer` 均默认 `block_quota=2`、每 block 32 个 warp。D-profile-v2 的大块传输流中实际看到 `gridX=2, blockX=1024`，每 rank 288 次该核；不同 rank 的整段捕获平均每次约 2.40–2.55 ms。另一传输流的平均值约 9.2–9.5 µs。这里按核名/流分组，尚未通过独立标记将每次调用归因到具体请求和传输方向；它不是 decode miss 成本表。

源码确认 all-layer 核在每个 warp 内循环处理层，默认批量合并并不会自动增加并行 block。后续应先对同一 per-layer 核独立测 quota 2/8/16，再在相同 quota 下测层分组；同时观察完整 Graph 时间，避免为了导入抢占 SM/内存带宽。不能把更大的 quota 直接当成已验证优化。另一个候选是复用已有 VMM 校验的 CPU 行快照，在真实 index 行连续时直接 pinned H2D 到目标切片，省去临时 GPU 张量和 scatter；索引行布局须独立验证，不能从主 KV 的连续性推断。

## 同 NUMA 四 rank 的复制并行小测

[聚合结果](cpu-parallel-copy-v1.json)，SHA256 `db33403e253a0b56f9826b8793b8ae78a080a047953d0df67715ffc85a96d219`。D-v10 退出并释放 GPU 后，在固定镜像的纯 CPU 容器中运行，NUMA 0、CPU 0–31/64–95，四个独立进程模拟同节点四个 rank，每 rank 固定 intraop=1。每次复制 60 层主 K/V、28K BF16 行，共 860,160,000 B，16 段区间；线程池只按不重叠的层切分。两轮 ABBA/BAAB 顺序，源、目标、保护区逐字节验证通过。内存为合成 pageable 张量，不代表实机 pinned 池或端到端测量。

| 每 rank 复制线程数 | 每轮最慢 rank 耗时的中位数 | 相对单线程速度比 |
| --- | ---: | ---: |
| 1 | 166.46 ms | 1.00× |
| 2 | 149.67 ms | 1.11× |
| 4 | 167.38 ms | 0.99× |
| 8 | 211.43 ms | 0.79× |

并行复制没有给出足以解决开放环积压的收益证据，不接入正式热路径。下一步优先审查将已分配请求的 CPU 主 KV 恢复放在后台、保持全 rank 就绪与 slot 生命周期安全的可行性；这是虚拟 PD 导入工程，不归因于低 miss 选层。

## CPU 主 KV 导入复制小测

[聚合结果](cpu-main-kv-runs-v1.json)，SHA256 `071b801f5dcba70f640047f732e39c32b00dfe43766f74c5e898cd9757661760`。这是独立合成 pageable CPU 小测，不是模型运行、pinned host 池或端到端收益。模型诊断当时尚在加载权重，没有与正式测量窗口重叠。

固定镜像、单 CPU 核、NUMA 0 分配约束、PyTorch intraop=1；60 层 K/V，每层每份 `[28000,1,128]` BF16，共复制 860,160,000 B。源布局包含未复制的 index 平面。目标连续区间之间有守护行，物理顺序与源顺序相反；先验证全部字节和守护行，再做 3 轮 ABBA/BAAB 配对。准备、清零、校验不在复制计时内。

| 连续区间数 | 原 index_copy 中位数 | 分区间 copy 中位数 | 每请求规划中位数 | 配对速度比中位数 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 301.31 ms | 123.61 ms | 0.092 ms | 2.43× |
| 4 | 303.22 ms | 126.50 ms | 0.162 ms | 2.38× |
| 16 | 304.72 ms | 136.60 ms | 0.194 ms | 2.24× |
| 64 | 303.55 ms | 174.79 ms | 0.310 ms | 1.73× |
| 220 | 306.38 ms | 303.54 ms | 0.670 ms | 1.01× |

少量长区间值得候选优化；约 220 个区间时 Python 调用开销基本吃完收益。是否接入、采用何种阈值，应由真实分配的区间直方图、Nsight 导入占比和整模对照共同决定。CPU 模块目前默认不接入生产，不改变 CUDA 事件、提交顺序或缓存语义。

## 独立模型诊断

最初的 `D-profile-v1` 采用 1.5 req/s、120 秒 warmup、预检合格后触发 10 秒 Nsight 的计划，但最终未触发 GPU 捕获。后续 v2 已取得真实 trace，具体回执见下方实测更新；两轮均不属于 clean 曲线。

原始请求、token、KV 与 Nsight 文件只留在私有远端。本目录只收录可复核的聚合结果。

### 实测更新

`D-profile-v1` 于 2026-11-30 UTC 19:24:11 启动，19:47:50 以退出码 0 结束，`OOMKilled=false`。120 秒预检时仍为 T0，活跃请求数 31–32，因此未触发 NVTX，没有真实 GPU trace。180 条预热请求成功排空，后期 drain 观察到 T16、B38。每个 rank 的 180 次预热 host restore 中，实际行映射的连续区间数为 1、2、5、6、7、10、11、12、15 或 16。`whole_restore` 含校验、索引 GPU enqueue 等开销，纯 CPU 复制耗时应参考独立小测。

64 段复制上限仍为候选，正式开关默认关闭。kit-v9 清单 SHA256 为 `d201158dec99e3953e724853ad0066a9deb0b9af371031dcbd61d59ada890c55`。64 项本机和固定镜像 CPU 测试通过，该 kit 尚未运行 GPU。

`D-profile-v2` 的 26 项 CPU 测试通过后，于 2026-11-30 UTC 19:58:03 启动 GPU 诊断。预检未通过后在早期 drain 捕获，退出码为 0，180 条非资格请求全部完成并排空。私有 `.nsys-rep` 为 151 MB。SQLite 记录 10.031688914 秒，两端各裁剪 0.5 秒，纳入分析的 9.031688914 秒内，每 rank 有 7 次完整 commit 和 107 次完整 Graph。 [v2 聚合](arrival-import-profile-v2.json)

各 rank 的 commit 中位数约 393 ms，`whole_restore` 为 309–369 ms，最终 event 等待为 8–11 µs。恢复区间内 CUDA runtime 的 host API 耗时约 1.7–2.1 ms。`whole_restore` 包含 CPU 主 KV 写入、验证和 GPU index enqueue。controller 全程 467 次 tick、0 次 `busy`，249 次判定为最优可行容量下仍有排队，之后观察到 T24、T32。该窗口处于 drain，正式稳态吞吐待 clean 测量。 [v2 聚合](arrival-import-profile-v2.json)

kit-v10 是下一候选，使用 64 段 CPU 主 KV 复制上限，并加入耗时拟合守卫。单个 B32=10 ms 样本对 B12 的预测由旧版 0 修正为 3.75 ms，正常可行拟合保持原值。此用例尚不能解释 v1 的实际状态。本机验证为 73 项通过、1 项跳过、50 个 subtest。v10 固定镜像验证为 135 项通过、1 项跳过、46 个 subtest。v10 清单 SHA256 为 `e0a3daf86ed14e28a6d49b702df422c9fe46cfa5c9706346983d640593d59e0e`。

首次 v10 启动因 CPU pytest 更新 `.pytest_cache/v/cache/nodeids` 被源哈希门槛拒绝，源码未变，GPU 请求数为 0。原清单及失败记录保留。最终清单排除此缓存，SHA256 为 `e2a40175df462fc2650934204a2d5908f200bc3a6eb42803fa0c9f465c39eef8`。

clean v10 于 2026-11-30 UTC 20:24:16 启动，容器 `minimax-tp8-arrival-d-v10-runs64`，ID `05924bced7ba932ae12c5d3a9e2d3384579f70a13e4fa4a7571cd66a408da4e6`。计划为 1.5、1.75、2 req/s，warmup 120 秒、测量 120 秒、drain 180 秒，负面结果见上方“D-v10 无插桩结果”。全驻留 A、自动 D、随机 R 将使用相同版本和复制设置。目前没有合格的三方稳态曲线或实机收益结论。
