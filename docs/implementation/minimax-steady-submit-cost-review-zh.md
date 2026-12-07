# MiniMax steady 提交路径审查

范围是原有按层方案、固定 SGLang 源和同配置 TP8 诊断。下列各项为独立消融候选，当前未实现。微批研究独立。现有 `allocated_host_writeback` 合并已分配 host 行的取址，`batched_writeback` 合并按层 D2H，`combined_peak_readback` 合并两个峰值的主机读回。先记录本轮实际开关和命中，再考虑新增项。

- **控制周期。** `Runtime.observe/tick` 每周期由 rank 0 执行两个 `Ceiling._peak_page`，各构造活页张量、清除 free 页、归约。候选为定形状 CUDA 归约或复用临时存储，保持 1-based 页、0 sentinel、ceiling 以上 parked、`staged_pages` 合并和 `(top+1)*page_size` 语义。先做已有 combined readback 消融。消息若确实有开销，再考虑用固定尺寸 CPU 张量替代 `broadcast_object_list` 的序列化，同时保持通信组、触发周期和决策字段。Nsight 以真实 decision 计数标出普通步和每 8 步控制周期，量上一个 Graph 结束到下一个 Graph 开始之间的归约、D2H 同步和 Gloo/API 空档。 [控制器与归约](../../runtime/elastic_device.py)
- **同级扩容。** `Runtime.apply` 的容量检查会读取本 rank hot peak，紧接的 `resize` 再读一次。可以在同次无 allocator 变更的调用传递本 rank 已核对的 floor。若请求对齐值已达到 `(ceiling+1)*page_size`，还能省去这次读回，因为这是含 padding 的理论上界。请求值等于当前 ceiling 无法保证这一点。不要把 rank 0 的观察当作各 rank floor，或跨实际 allocator 变更缓存。以实际同级 grow receipt 为锚，量同步次数和下一 Graph 的空档，切级和固定状态分别计时。 [同级容量检查](../../runtime/elastic_device.py)
- **长请求写回。** MiniMax ratio 1 且 CPU 元数据表明所有备份记录已达到保留热槽 H 时，可取 `req_to_device_buffer[:, H]` 的实际 slots，省逐请求 clamp 运算。其他模型、短行和过滤情形保留原逻辑。host 目标仍取实际记录，驻留源仍用未截断的逻辑行。先量实际取址 launch 数，再决定是否值得增加开关。Nsight 核对 schedule 取址、备份流 event、下一 replay 前的间隔。保证 D2H 字节与目的地址一致，并复测长尾、page 边界和请求槽复用。 [写回代码](../../runtime/elastic_kv.py) · [异步正确性门槛](../../runtime/cuda_allocated_host_overlap_gate.py)

固定 SGLang 的 ModelRunner 在下一次 Graph 启动前等待备份，保护同一保留热槽的下一次覆盖。保留 producer/backup/consumer 事件。Graph 选择的 Python key 无 GPU launch。原生 `num_real_reqs.fill_` 是 Graph 输入，只有确认 trace 里出现可消除的重复节点、并保持 padding 等语义时才考虑融合进既有输入准备。

## 12 月 1 日新增候选：无回写层时省去行准备

已实现默认关闭的 `features.skip_empty_host_writeback`，仅适用于 MiniMax steady。所有受管层上一轮均为驻留、且关闭 write-through 时，没有任何层需要 D2H，但原路径仍逐请求取得 host 行并 `cat`。候选保留 host 页在原边界的实际预留，省略已预留页的切片、拼接和无用备份准备；不推进表示已回写数据的水位。首次卸载仍须从驻留 KV 刷新完整历史。其他模式及不支持的元数据回退原路径。

已只读核查固定镜像 `e7399a46` 的 `pool_host/hisparse.py::alloc_paged_token_slots`：在按页对齐的已有预留范围内只返回切片，没有额外分配副作用；跨页时必须保留原生分配和页表更新。CPU 测试覆盖跨页、首次卸载、后续正常回写及槽复用。它尚未通过真实模型/GPU 复验，不在本轮固定 T0/T8/R8 的冻结 kit 内，也没有性能收益结论。

`MM_STEADY_RESIDENCY=1` 只观测 D/E 的实际驻留，层名单仍可改变。用状态回执界定窗口，或明确采用固定级别策略。优先在固定实际 B、固定卸载名单的共同窗口做同臂单开关消融。控制步、普通步、同级 grow、正向换层与备份分开。新增候选先走 CPU 和 TP4 正确性，再用 TP8 同波 clean 及 profiled twin 验证。现有数据不足以估计这些候选会节省多少 decode 时间。
