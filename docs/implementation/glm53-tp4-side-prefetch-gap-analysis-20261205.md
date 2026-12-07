# GLM-5.3 TP4 side-stream：差距归因与 async 优化

2026-12-05 21:27–22:11。承接 [clean 复测](glm53-tp4-side-prefetch-clean-retest-20261205.md)。目标：定位 fixed S6（serial/side）与 HMA all-pages-resident 之间的性能差距，并尝试优化。

## 结论

1. **差距不在 resolve、attention 读路径或 gather。** 三臂的 GPU 内核工作量几乎相同（busy 5.71–5.78 ms/step）；attention 0.365 ms、MoE 1.11 ms、GEMM 2.06 ms 三臂一致；resolve 只差 49 µs，serial 的 gather 仅 52 µs。
2. **差距主要是同步调度下的 GPU 空闲。** sync clean 口径每步 10.4–10.9 ms，但 GPU busy 只有 5.7–5.8 ms；fixed 两臂的 GPU idle 比 resident 多 1.3–1.8 ms（Nsight 口径），clean 口径暴露约 0.54 ms。每步 CPU/调度时间把 GPU 留空，fixed 路径的额外 Python/解析工作让空闲更长。
3. **打开 async scheduling 是有效优化。** TP4 shortwave 的 step p50 从 10.9 ms 降到 6.1 ms，吞吐 363→655 tok/s（+80%）；resident 10.4→5.95 ms（+75%）。step 已接近 GPU busy（5.76 ms），GPU 接近满负荷。
4. async 下 side-stream 终于体现收益：side 比 serial 快 42 µs（serial 的 gather 暴露 52 µs，side 只剩 8 µs 未覆盖），与 profile 一致。
5. async 下 fixed 与 resident 的剩余差距只有 0.12–0.16 ms（2.0–2.7%），来自 resolve（49 µs）、gather（side 8 µs / serial 52 µs）和约 50–80 µs 的 host 读/CPU 残差。之前 sync 口径的 5% 差距不是卸载策略本身。

## 每步内核归因（sync，D64–D80，68 rank-step，中位数）

profile：side 用已有 `glm53-tp4-side-analysis-EPcC7HZG/profile.sqlite`；serial/resident 为本次新抓（见证据）。单位 ms。

| 指标 | side | serial | resident |
| --- | ---: | ---: | ---: |
| GPU busy（kernel 并集） | 5.784 | 5.711 | 5.761 |
| GPU span | 11.015 | 11.416 | 9.561 |
| GPU idle（span−busy） | 4.78 | 5.32 | 3.50 |
| attention（sparse MLA split+merge） | 0.365 | 0.364 | 0.365 |
| MoE | 1.109 | 1.111 | 1.116 |
| GEMM | 2.061 | 2.065 | 2.067 |
| index Top-K | 0.377 | 0.370 | 0.370 |
| resolve residency | 0.092 | 0.092 | 0.043 |
| gather（未覆盖部分） | 0.066（0.008） | 0.052（0.052） | 0.021 |

- 三臂 GPU busy 相同 → 卸载没有增加实际内核工作量；差异全部是等待/空闲。
- attention 内核完全一致 → hot 布局没有拖慢读路径。
- serial 的 52 µs gather 完全暴露；side 隐藏到 8 µs（88% 重叠），与分支 profile 一致。
- resident 的 0.021 ms「gather」是分类误标（resident 路径的 staging/copy 类内核），不影响结论。

## async 优化结果

同一 trial 源码，仅把 `model_options` 的 `async_scheduling` 改为可切换，并在 launcher 透传 `VLLM_GLM_ASYNC`；引擎参数确认 `'async_scheduling': True`、`FULL_DECODE_ONLY`、B4/Graph4。640 个输出 token 与 sync 基线逐 token 相同（tokens sha `bcf5e5d2…`）。

| 臂 | sync p50 (ms) | async p50 (ms) | 提升 | async tok/s |
| --- | ---: | ---: | ---: | ---: |
| HMA full resident | 10.408 | **5.949** | 1.75× | 670 |
| Fixed S6 serial | 10.937 | **6.111** | 1.79× | 655 |
| Fixed S6 side-stream v2 | 10.971 | **6.069** | 1.81× | 657 |

两次独立 repeat（async2/async3）偏差 ≤ 0.02 ms。async 下的差距：

- serial − resident = +0.162 ms（+2.7%）
- side − resident = +0.120 ms（+2.0%）
- side − serial = −0.042 ms（side 首次更快）

## 对 TP8 C9 的含义

TP8 fixed-wave 的 clean 已经开 async（handoff 记录），所以 TP8 倒序 S36 的 3.5 ms 差距不能用「同步调度空闲」解释；但本次 TP4 结果说明：

- 不要从 resolve 或 attention 读路径找大头；先按每步 GPU busy/span、host 读字节和 idle 归因。
- 固定层路径本身的内核增量只有几十 µs 量级；TP8 若差距仍是毫秒级，优先查 host→device 的实际换入字节、准入差异和 TP 同步，而不是 attention 布局。
- TP4 clean 协议应开 async 再比较；否则量到的是引擎调度差异。

## 证据与复现

- sync clean：`$ROOT/glm53-tp4-side-clean2-20261205-202853`
- 归因 profile：`$ROOT/glm53-tp4-side-attr2-20261205-213459/out/{serial,resident}-profile.sqlite`；side 用 `$ROOT/glm53-tp4-side-analysis-EPcC7HZG/profile.sqlite`
- async：`$ROOT/glm53-tp4-async2-20261205-214927`、`$ROOT/glm53-tp4-async3-20261205-215911`
- 分析脚本：`/tmp/glm53_attr.py`（Nsight SQLite → 每步 GPU span/busy/分类；本次未入库）
- 全部容器已退出；GPU 0–3 空闲。

## 后续实验协议（自 2026-12-05 起默认执行）

- **所有 clean 对比默认 async scheduling = 开启（overlap scheduling）**，三臂同一开关；只有专门诊断“同步调度开销”时才关，并在结果里标注 sync，不与 async 结果混表。
- 报告必须附引擎参数证据（\`'async_scheduling': True\`）、tokens 逐 token 相同证据、B/Graph 桶和实测 p50/p95/吞吐。
- 旧 TP4 kit 的 launcher 不透传 \`VLLM_GLM_ASYNC\`；若不补这一行，async 设置不会进入容器，测到的仍是 sync（本轮已踩过）。
- 固定设置沿用：14L、TP4、S6 倒序 \`[4,5,8,9,12,13]\`、B4/Graph4、4 条封存 P、160 D token、host pool 8 GiB、NUMA0。
- 已冻结可直接用的 async kit：\`$ROOT/glm53-tp4-async-kit-r1\`（见该目录 README；本轮 async 结果由此配置产生）。
