# MiniMax 开放环到达率与稳态吞吐

`benchmarks.minimax_arrival_steady` 汇总 A、D、R 各个到达率独立测点。每个测点由客户端单调纳秒时钟记录计划、实际发送、SSE 增量和完成时间。真实服务接收时间可选，提供时须转换到同一时钟域。队列和活跃计数必须来自实际运行。尚无实测时不生成测点。

```bash
python -m benchmarks.minimax_arrival_steady A.json D.json R.json \
  --warmup-s 60 --window-s 120 --bins 6 --plot arrival-throughput.pdf > arrival-summary.json
```

时间参数是用法示例。先固定所有臂与测点共同使用的预热、窗口和分桶，再运行比较。各输入只取 `[offer.start_ns + warmup, offer.start_ns + warmup + window)`。窗口必须落在开放环注入期间，预热与 drain 不计入。共享盘预读在计时之前完成。计时内实际 H2D 和 native slot 填充应保留在服务路径中。

## 输入

| 字段 | 含义 |
|---|---|
| `schema`, `arm`, `target_rps` | `minimax-arrival-trace-v1`、A/D/R、设定到达率 |
| `decode_only`, `boundary_tokens_excluded` | 两者均为 true，生成累计计数只包括 D token，排除 P 边界 token |
| `offer`, `measured` | `start_ns`、`end_ns` 分别标出预定注入区间和其中的测量阶段。若提供测量阶段，分析窗口必须完全落在其中。 |
| `planned_requests`, `decode_tokens_per_request` | 客户端从冻结计划记录的总请求数和每条解码工作量 |
| `requests` | 每个计划项含 `scheduled_ns`、`sent_ns`、`received_ns`、`completed_ns`、`successful` 和 `events`。后三个时间字段可为 null。失败另记 `failed_ns`。仍须保留未发项。发送指 HTTP dispatch，收到指服务端接收。 |
| `events` | 有序的 `[观察时间_ns, 累计生成 token]`。从 0 求差，保留窗口外观察以正确计算首个增量 |
| `samples` | 按时间严格递增的 `time_ns`、`server_queued`、`active`、`client_pending`。最后一项指到计划时刻仍待发。覆盖窗口两端，采样间隔至多半个桶 |

## 输出的解释

同时报告设定、实际计划、客户端 dispatch、服务接收和完成率。服务接收资料不全时，实际率图使用明确标注的客户端 dispatch。计划率图保留未达速率的测点。图上实心点表示满足筛查规则，叉号是未通过窗口的实测交付吞吐，稳态字段为 null。

吞吐是客户端观察到的解码 token 交付速率。每个 SSE 事件按其观察时刻计入该次累计增量。请求在窗口之外结束时，窗口内已经交付的 token 仍计入。合并事件可能跨越边界，报告另列其数量。现有观测无法把包内各 token 恢复到 GPU 精确生成时刻。

筛查使用各桶时间加权队列均值和 token 率。持续队列增长、计划和实发不符、完成失衡、采样缺口或桶吞吐波动都会阻止标稳。与窗口有关的未发、失败或在 drain 截止仍未完成的请求一律阻止标稳。若声明了服务接收遥测，缺失相应回执也会阻止标稳。默认要求各桶 token 率落在均值的 80–120%，速率比较的计数偏差容许 1 条或 10% 中较大者。队列增长要求末桶高于首桶至少 2 条或计划总量的 5% 中较大者，且至少一半桶数对应的相邻变化为上升。该筛查属于经验窗口判定。汇总只输出计数、速率和状态，不复制请求时间明细、token ID 或文本。
