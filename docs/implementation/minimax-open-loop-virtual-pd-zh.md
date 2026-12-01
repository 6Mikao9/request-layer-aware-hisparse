# MiniMax 虚拟 PD 开放环吞吐实验

目标是在相同 TP8 配置与到达序列下，比较自动选层 D、随机选层 D、全驻留 A 的实际请求到达率与稳定阶段输出吞吐。现有固定波只覆盖同步批次内的解码时延，不能通过批量或 TPOT 换算请求到达率。

## 12 月 1 日用户新增的实验准则

先确认测点能回答问题，再投入正式计时。自动与随机均为 T0 时，名单没有实际作用，不继续跑该点的随机种子、长窗口或 profiling。已完成的 B32 观测保留；未完成的 B32 全驻留对照停止。全驻留只在已筛选出的有意义压力点上作为必要基线，不能为了凑齐矩阵继续消耗卡时。

开放环入口先短预检实际卸载、batch 和排队。低压未触发机制的点跳过测量阶段，排空后再尝试更高压力；不得人为强制卸载来冒充自动选择。保留预检回执和跳过原因。进入 clean 正式计时前，另用短诊断确认相关层的 miss/换入工作；诊断结果不混入 clean 吞吐。只报告真正观测到的稳态，过载点另外标出。D-v3 已完成八 rank 的 B1–64 动态 batch CUDA Graph 捕获，但在 CPU KV 源库预读时触发主机 OOM，未发送资格请求、无吞吐测点。失败保留，先迁出自有旧内存盘并补上加载后预读前的 NUMA/cgroup 门槛。

## 最小接线

1. 复用 `benchmarks/sglang_arrival_client.py` 的固定时间表、独立提交和 SSE 记录，以及 `sglang_stream_client.py` 的增量 token 计数。每个 arm 使用相同时间表、相同输入、相同输出预算和新运行目录。验证提交线程和并发连接足以跟上时间表，保留计划时间、实际 dispatch、服务入队和完成时间。
2. 在计时前，从同一个带签名的 TP8 P capsule 校验并材料化所有输入和各 rank 的 main/index KV 至有内存预算的本地 staging；记录 staging 字节、NUMA 位置以及就绪证据。三个 arm 使用相同 staging 约定。计时内仍包含请求抵达、必要的 CPU staging 到目标 pinned host / GPU KV 池写入、TP 投票、排队和 decode。共享盘读入及 P 计算在计时前完成。当前 restore 把磁盘读入、哈希和复制耦合在一起，需新增预校验的只读 staging reader；仅做一次预读无法保证长测窗口中无磁盘回读。若无法形成可控的 staging，结果另标为包含存储导入的服务吞吐。
3. 将每次到达的唯一 transport RID 显式绑定到封存的 source RID。`minimax_native_tp8_capsule.py` 的 restore 依赖 source RID 核对 manifest、路径、range receipt 和 rank；source RID 保持原值。scheduler 请求、slot 生命周期和导入回执使用 transport RID，禁止并发请求共享可写 KV/host slot。根据现有 resident/HiSparse receiver 分别验证各 rank 写入，完成单条请求的原生发布后即进入正常调度。移除新入口上的全 cohort 屏障依赖，保持旧波路径原样。
4. 不安装固定波观察器。`minimax_pd_steady.py` 一次提交整个 cohort，`minimax_steady_window.py` 强制每步同 RID、同批量、精确未填充 Graph。新入口使用正常 scheduler 与预捕获的 variable-B buckets。各 rank 记录实际 B 和 bucket、重放/回退及空调度；验证非 bucket 批量的 padding、请求加入/离开和 host slot 回收，记录 Graph 覆盖率。三个 arm 固定 Graph bucket 配置、overlap、共同 KV 实际预算、采样和 P 身份。自动/随机 arm 共享正常容量控制；每个随机 seed 固定层顺序并保留随时间实际 offload 层数。T0 区间没有选层效应。

## 报告口径与门槛

- 预先指定同长度的稳态墙钟窗口，前置独立 warmup/ramp，并保留末尾 drain 用于完整性检查。主图 X 使用预先计划的外部请求到达率 reqs/s；另列窗口内实际 HTTP dispatch 率和服务接收率，核验负载发生器确实兑现计划，不能把发送端回压后的较低到达率冒充原计划负载。Y 以同一窗口内全部请求实际产生的 D token 增量除以窗口秒数，包含跨窗口请求，排除 P 已知的边界 token。优先用服务 token 发布计数；若仅能取 SSE，按同一客户端单调时钟统计完整事件增量，并标明客户端收包口径和合并事件。整次运行含 drain 的 goodput 不进入此曲线。
- 同时报告完成请求率、活跃与等待队列、失败/拒绝、导入时延和 Graph 回退率。用窗口分段检查队列与完成率；持续积压的点可以报告该负载下的输出率，并标作过载。不得通过等待响应、信号量回压或一波完成后才能发送来改变计划到达节奏。
- 先做小规模交错到达正确性测试，包含同一封存输入的并发重用、两个批量 bucket、尾页与 slot 回收，以及某请求的多 rank 校验失败。再进入 TP8 的有压力实验。现有证据已经验证固定波与不同固定批量，尚未验证该 capsule 的独立发布和生产式 variable-B Graph。正式性能继续使用已有全词表 logits / 逻辑 TopK 正确性门槛。

## 12 月 1 日接续

用户再次确认 reqs/s 曲线需要全驻留 A：与自动选层 D、随机选层 R 使用相同源请求、到达时间表、GPU KV 字节预算、Graph 和 overlap 条件。A 不要求出现卸载；若其排队持续增长，显示为过载证据，不伪装成稳定吞吐。D 筛出有实际机制作用的压力区后，再跑相同压力区的 A/R，避免重复全驻留等价测点。

刚才追加的 Issue 技术 demo 请求已撤回。vLLM 适配交由反重力负责。本任务继续 SGLang 开放环对照，历史 vLLM 近零 miss 和约 37 ms 的读数保留为诊断。

聚合数据绘图入口：`python -m benchmarks.minimax_arrival_steady --summary <D聚合JSON> --summary <R聚合JSON> --summary <A聚合JSON> --plot curve.png --plot curve.pdf`。仅复制聚合指标到本地；raw请求/轨迹继续在私有远端。计划到达率为主横轴，服务实际接收率另面板核验。连续已测稳态点连线，已知缺失测点与过载点断线，过载显示观测吞吐叉号，不能借连线填补未测区间。

### A/R 启动前的配对核验

- 压力证据应绑定 D 的实际配置对 SHA、投影后端及扩展 SHA、镜像与运行库 SHA、全部八 rank 固定显存预算回执和原生解析的容量。A 与 D 比较共同的实际字节预算、投影和 Graph/overlap。原生全驻留 A 的可用行数和饱和并发是测量结果，可与 D 不同。R 的 `random_residency.source_pair_sha256` 必须对应 D 实际消费的配置对，并核对除选层顺序及随机元数据外的资源和控制器字段一致。 [压力证据入口](../../benchmarks/minimax_arrival_run.py#L134) [随机配置来源](../../benchmarks/minimax_random_residency.py#L106)
- A 可因原生容量将请求留在预分配队列。即使 SSE 吞吐已成平台，长期到达多于完成且服务队列同步上升，仍标为过载。小幅漂移用窗口首尾各约三分之一的队列均值作比较，要求差至少两条、相邻桶上升次数至少为桶数向下取整的一半且上升多于回落，并用整个窗口至少两条的到达减完成余额确认。服务接收可证时用接收数，否则显式标记客户端发送口径。大幅积压仍由原阈值捕获。后处理重算时保留冻结运行的原判定和同一原始窗口。 [稳态汇总](../../benchmarks/minimax_arrival_steady.py)

## 12 月 1 日凌晨实际启动记录

D-v4 完成模型加载及 Graph 捕获后，在新增的内存快照包装器处失败：固定版本 Scheduler 没有 gpu_id 字段，八 rank 均报 AttributeError。退出码 1、OOMKilled=false，零请求、零吞吐测点。失败目录和源码保留。已改用固定版本的 canonical runtime_context.get_device().gpu_id；实际安装包装器回归覆盖八个 rank，固定镜像 47 项 CPU 检查与 NUMA 快照检查通过。

D-v5 在实时八卡空闲、主机与 NUMA 预算检查后启动。源清单 SHA256 为 4292e00a36629ebc1564e5ce63b0ee9f041bdcf3092921b19a2a62898a0f22b8；自动/随机配置来源一致，投影库 SHA 仍为 45e7c09451712a7a2dc3c732184c6cdc6588c0ee73dc776b52c181dad16429be。后续传输资格与过载结果如下；启动本身不代表 GPU 验证通过。

### D-v5 首点与 D-v6 导入对照

D-v5 的 16 请求传输资格检查完成：全部八 rank 的实际批量 1/7/9/15/16 均使用 full CUDA Graph 和 overlap，主机源库预读门槛也已实机通过。2 req/s 的 120 秒观测窗口收到的输出为 401.56 tokens/s，完成率 0.8583 req/s，到达比完成多 137 条，队列与驻留状态持续变化，180 秒排空期限未完成，因此这是过载诊断，不是稳态胜负结果；后续更高率未运行。原进程已退出，输出全部保留。

源码审查发现旧入口使用 pageable 源库，restore 已支持 pinned 源的 nonblocking H2D，但开关未启用。D-v6 只启用现成的最终源库直接 pinned 分配，不保留额外 pageable 副本；每 rank 源库仍是 20,470,210,560 B。保留所有行验证、16 源逐字节资格检查、事件等待和 TP 提交顺序。CPU 门槛 48 项通过，候选到达率为 1.5/1.75/2 req/s；A、R 的准备脚本使用同样开关与显存预算，压力证据绑定 pinned 模式与字节数。D-v6 已启动，实际收益尚未验证。不得从源码热点直接断言 v5 的全部差距由导入造成。

D-v5 的同一 120 秒窗口内实际收到 240 条请求，八 rank 全部完成 KV 提交的是 107 条；已接收但未全部提交的数量由 81 增到 214。采样的预分配队列均值约 133.99，held-fill 均值约 0.31，说明主要可见积压发生在准入前。完整提交的 rank 时间差 P95 约 1.27 ms，但接收到提交本身包含排队、恢复、事件等待和 TP 协调，不能解释为纯复制时间，也不能据此排除同步或调度瓶颈。私有远端 `D-v5/import-latency-aggregate-v1.json` 保留统计。

### 稳态曲线与延迟的读法

每条请求固定输出 512 个 D token。因此低于饱和、无持续积压时，三条吞吐线本来就应接近 `tokens/s = 512 × 实际 reqs/s`。比较重点是同负载下的延迟、队列及各臂最高已验证的可持续到达率；不能把低负载线重合解释成方法无效。有限测窗只证明所测点，不代表已经精确找出容量上限。

`benchmarks/minimax_arrival_latency.py` 可对私有 trace 做不含 RID、文本或 token 的延迟聚合。按正式窗口内计划到达的请求定义 cohort，完整列出完成、失败、未发送及右删失。接收至首次 D 收包包含准入、导入、decode 和 SSE；不命名为纯队列等待。D32–D288 的客户端 TPOT 只用可单独辨认、且都在测窗内的端点，不插值补出合并事件。完成子集与全部到达的分母分开。

### 冻结 v6 之后的汇总修正

本地已修正三处判定问题，并通过定向 CPU 回归：每个完整排空的 D 点写不可变的合格点前缀，后续高压失败不再抹掉此前可用于 A/R 的点；客户端按原期限完成后，最多等 3 秒取得新鲜的服务端空队列样本；各臂统一使用正式窗口内的八 rank Graph/overlap 证据，排除 warmup/drain。失败点不能加入合格前缀。在跑的 kit-v6 没有被修改；若重算其结果，须另存修正版聚合，保留原回执，且不得事后挑选更好看的稳态子窗口。

### 若导入仍限制吞吐，先测什么

先测真实 capsule 的恢复微基准，不重复加载整模：使用相同 NUMA、线程数、stream、原生 host backing 和目标行布局，拆开 CPU 行校验、CPU 主 KV scatter、H2D/scatter、完成事件等待及 TP 提交。Nsight 活动与 host 时钟分别记账，不能把接收到提交的总时长叫作 H2D 时间。微基准不能替代真实服务性能。

较小的改动是 CPU 主 KV 的连续区间复制。原生 host allocator 复用释放页后不保证连续；只能在本次行向量严格按输入顺序逐行加一、范围合法、源及目标 BF16 行连续时，用 `narrow(...).copy_(...)` 替代 `index_copy_`，其余映射原样回退。`rows.is_contiguous()` 只描述索引张量布局，不能证明行号连续。GPU index 和 VMM 物理覆盖检查保留，事件、八 rank 提交和 slot 生命周期保留。此开关现已实现，真实服务收益仍待验证；若成立应归于导入路径，不归于低 miss 选层。

### D-v6 完整负载点与 D-v7

D-v6 的 pinned 源库、16 源逐字节恢复、八 rank 变批量 Graph/overlap 均通过。1.5 req/s 的 120 秒正式窗口输出 408.8833 tokens/s、完成率 0.8333 req/s，到达比完成多 80 条，队列增长且层状态变化，仍是过载。含预热的 270 条请求随后全部排空。后续 1.75 req/s 的续跑由本任务停止，保留未完成诊断，不列为完整测点；手动退出码 137，OOMKilled=false。停止时 Docker 的退出事件延迟，之后已复核实际进程退出、八卡均为 0 MiB/0%、无计算进程。不能把 v5 的 2 req/s 与 v6 的 1.5 req/s 直接相除，宣称 pinned 的因果加速。

在服务器 NUMA 0 上完成 CPU-only 布局微基准：BF16 源 `[60,3,28000,1,128]`、目标 `[2,60,28288,1,128]`，主 K/V 每次写入 860,160,000 B。交替运行 6 次，验证写入及相邻 guard 行，不初始化 CUDA。单线程的中位数为 `index_copy_` 296.21 ms、连续复制 118.81 ms；8 线程分别为 48.57 ms、25.45 ms。固定 SGLang ModelRunner 的源码设置 `torch.set_num_threads(1)`；微基准采用普通 pageable 张量，不能等同于真实 registered/pinned host 池或服务耗时。

新增 `--contiguous-arrival-copy`，默认关闭。A/D/R 的压力证据都绑定该开关；各 rank 的 CPU copy 累积计数记录真正触发连续复制或回退的次数。保留原有 aminmax/unique、范围及字节验证，未改变全局 Torch 线程数。55 项本地和固定镜像 CPU 检查通过。D-v7 在实时八卡及 NUMA 门槛通过后于 UTC 18:48 启动，源清单 SHA256 `8daa94e0c786edffb5a0caf26a8089e1281d8da7b6afba7b27e5d209e8bc08d8`，候选为 1、1.25、1.5 req/s；尚未获得新 GPU 资格或稳态结果。

### 全驻留对照与过载资格分开

只允许 D 稳态点进入 A/R 对照，会遗漏有价值的负面结果：同一到达率下，D 可能已经持续卸载并过载，而 A 仍能稳定运行。新增离线 v2 证据工具，将机制、观测完整性和吞吐状态分别判定。持续混合驻留、八 rank 状态与 Graph/overlap、真实到达及完整排空都通过时，确认过载也可用于同负载 A/R 对照；其 `steady_tokens_s` 始终为 null。层状态在正式窗口切换、T0、缺少排空或采样证据的点仍只作诊断，不悄悄挑选更好看的子窗口。

v2 核对冻结计划的 SHA、16 源身份、每条映射和计划时刻，以及 rank 0 的原生接收事件，输出不含 RID。原 v1 数据和在运行的 kit-v7 不变。新 kit-v8 只增加离线资格工具、独立诊断入口和对照资格读取；模型、worker、导入及调度热路径与 v7 相同。41 项定向 CPU 测试在本机和固定镜像通过，清单 SHA256 `970a2b3a032b2798be94e0a8651d9ba688b8b52776a92fdb8b28f97746b99738`。

Nsight 另用 `benchmarks.minimax_arrival_nsight`：单个 D 点通过原预检后捕获 10 秒，整轮标为 profiled，不能用于 clean 对照资格。此入口的 CPU 测试已通过，父进程 NVTX 触发子进程 CUDA 捕获仍需小型实机检查；尚无本轮 Nsight 因果归因。

### D-v7 结果：初期快路径没有变成稳态收益

16 源恢复、全部八 rank 的变批量 Graph 和 overlap 资格通过。1 与 1.25 req/s 在预检时均为 T0，分别完成 60、75 条后排空并跳过正式窗口。1.5 req/s 实际发生卸载，但正式 120 秒只观测到 354.4667 tokens/s、完成率 0.6167 req/s，到达多于完成 106 条，队列与层状态持续变化，并未在原定期限排空。原进程 UTC 19:17:20 退出，退出码 1、OOMKilled=false。负面结果与所有失败输出保留，不能作为稳态曲线或严格精度已通过的胜负结果。

CPU 计数表明前期连续区间会在 allocator 复用后变为散行：例如某次累计 393 条恢复中有 57 条对应的 K/V tensor 次数走连续路径，余下为 scatter。该计数包含资格及先前预检，不能直接当作正式窗口覆盖率，也不证明某一段是唯一瓶颈。固定源码审查确认导入在调度线程中执行，CPU copy、索引写入和原有事件等待都可能延迟下一次 Graph 提交；必须用独立 Nsight 对齐再归因。全驻留 A 与随机 R 的需求保留，尚无新的三方稳态结果。

### 独立导入诊断已启动

UTC 2026-11-30 19:24:11 启动 `D-profile-v1`，冻结代码清单 SHA256 为 `c5e8708ff84496fc18a995ad4b61270a086a6210fae2f3a4e892977c8704e67b`。使用同一 16 源、TP8、KV 字节预算、Graph、overlap 和导入复制开关；仅跑 1.5 req/s，warmup 延长到 120 秒以观察分配器复用后的碎片情况。其吞吐受插桩影响，不能代替 clean 测点。

父进程 NVTX 触发子进程 Graph 的独立小测已捕获 99 个 Graph kernel 节点；采集启动存在传播延迟，整模分析排除捕获窗口两端各 0.5 秒及截断区间。需要进一步验证全部八个 rank 的实际捕获。诊断同时保存 CPU 主 KV 行映射的连续区间统计、restore/commit/TP 投票主机区间、CUDA API 等待和 Graph 活动。CPU 区间不是纯搬运时间，Graph kernel 时间之和也不等于关键路径跨度；分别计算，不能相减后直接归因。

用户再次要求全驻留加入 reqs/s 曲线，已保留 A/D/R 三臂。固定 512 个新 decode token 时，未饱和且稳定的吞吐通常接近 `512 × 实际完成 reqs/s`，主要差别应看稳定负载上限、延迟与排队；不能把这段曲线斜率直接当作选层加速比。

### 独立诊断结果与下一步

`D-profile-v1` 于 2026-11-30 UTC 19:24:11 启动，19:47:50 以退出码 0 结束，`OOMKilled=false`。120 秒预检仍为 T0，活跃请求数 31–32，未开启 NVTX，也未获得真实 GPU trace。180 条预热请求全部完成并排空，后期 drain 才观察到 T16、B38。每 rank 的 180 次预热 host restore 实际行映射含 1、2、5、6、7、10、11、12、15 或 16 段连续区间。`whole_restore` 计量整次恢复调用，包含 CPU 主 KV 复制、行校验和索引 GPU enqueue 等开销。

连续区间复制的 64 段是候选上限，默认仍关闭。kit-v9 清单 SHA256 为 `d201158dec99e3953e724853ad0066a9deb0b9af371031dcbd61d59ada890c55`。64 项本机和固定镜像 CPU 测试通过，尚无该 kit 的 GPU 运行结果。其合成 pageable CPU 微基准见 [聚合结果](../../results/minimax-arrival-20261201/README.md)。

`D-profile-v2` 的 26 项 CPU 测试通过后，于 2026-11-30 UTC 19:58:03 启动 GPU 诊断。容器为 `minimax-tp8-arrival-profile-v2-0356`，冻结清单 SHA256 为 `490cc71dd826043398002cd5710935594edf8dbed6629269ecd36e320d434459`。预检为 false 后停止注入，在 drain 早期捕获。进程退出码为 0，180 条非资格请求全部完成并排空，私有 `.nsys-rep` 为 151 MB。SQLite 记录 10.031688914 秒，两端各裁剪 0.5 秒后分析 9.031688914 秒。每 rank 有 7 次完整 commit 和 107 次完整 Graph。 [v2 聚合](../../results/minimax-arrival-20261201/arrival-import-profile-v2.json)

各 rank 的 commit 中位数约 393 ms，`whole_restore` 中位数为 309–369 ms，最终 CUDA event 等待中位数为 8–11 µs。恢复区间内 CUDA runtime 的主机 API 耗时约 1.7–2.1 ms。这些数字将开销定位到整个恢复调用，区间仍包含行校验、CPU 主 KV 写入和索引 GPU enqueue。controller 全程记录 467 次 tick，`busy` 为 0 次，249 次判定为最优可行容量下仍有排队，之后观察到 T24 和 T32。以上属于 drain 诊断，正式稳态吞吐仍需 clean 测量。 [v2 聚合](../../results/minimax-arrival-20261201/arrival-import-profile-v2.json)

下一候选为 kit-v10。它使用 64 段 CPU 主 KV 复制上限，并为 `runtime/elastic_policy.py` 增加非负耗时拟合及无效预测守卫。回归用例只提供正的 B32=10 ms 样本，旧拟合对 B12 外推为 0，可能引发除零，修复后得到 3.75 ms。正常可行的拟合保持原值。该回归说明一种可能的失败路径，D-profile-v1 的实际原因仍待验证。

本机验证为 73 项通过、1 项跳过、50 个 subtest。v10 固定镜像验证为 135 项通过、1 项跳过、46 个 subtest。首次 v10 启动在源哈希门槛被拒绝，CPU pytest 修改了 `.pytest_cache/v/cache/nodeids`，源码哈希未变，GPU 请求数为 0。原清单 `e0a3daf86ed14e28a6d49b702df422c9fe46cfa5c9706346983d640593d59e0e` 与失败记录保留。最终清单排除此缓存，SHA256 为 `e2a40175df462fc2650934204a2d5908f200bc3a6eb42803fa0c9f465c39eef8`。

clean v10 于 2026-11-30 UTC 20:24:16 启动。容器为 `minimax-tp8-arrival-d-v10-runs64`，ID 为 `05924bced7ba932ae12c5d3a9e2d3384579f70a13e4fa4a7571cd66a408da4e6`。计划为 1.5、1.75、2 req/s，warmup 120 秒、测量 120 秒、drain 180 秒。该跑次已结束：两点持续积压，1.75 req/s 未在 180 秒排空；无合格三方稳态结果。完整负面结果与后续 D-v11 后台导入候选见 [12 月 1 日进展](../../results/minimax-arrival-20261201/README.md)。

## PD 驻留导入 quota 候选（尚未整模验证）

合成单卡测试已显示默认 `block_quota=2` 的并行度限制，详见 [小测证据](../../results/minimax-arrival-20261201/resident-ingress-quota-v1.json)。配置增加 `resident_ingress_block_quota`，只接受整数 2/8/16；缺省和显式 2 保持旧配置摘要与原生内核参数，8/16 只用于 MiniMax PD admission 的驻留层 H2D。decode miss 换入、D2H、warm、backfill、DSA/DeepSeek 均不改变。

这是入口搬运工程优化，不能归因于低 miss 层名单。候选保持 staging stream、完成事件与请求发布顺序；提交中途失败时先等已提交传输结束再抛出。当前 88 项 CPU 回归、71 项 subtest 通过，1 项跳过。独立 CUDA gate 已备好，尚未运行；整模型需另用新目录做开启/关闭消融，并核查是否抢占 decode 的 SM/内存带宽。A-v13 冻结测量没有接入该候选。
