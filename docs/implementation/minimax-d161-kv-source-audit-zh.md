# MiniMax 同前缀 D161 首次主 KV 分歧的源码审查

## 已观测边界

TP4 B14 的原生 B 与候选 D 使用同一 P 封存和强制前缀。两臂的四个 rank 各通过 511 步的 host 对本臂尾槽源数据校验。跨臂比较中，生成 D1–160 的全部 60 层 main K/V 逐字节一致。首次差异出现于生成 D161、快照 D162 的 L37/rank 0/row 0，最大绝对差为 0.125。到 D512，logits 最大绝对差 1.60376，RMS 0.08093，14 条中 3 条原生 argmax 不同，均无并列。

首个差异请求在 D161 的长度为 27,970，除以 128 余 66，除以 16 余 2。D 的 L35 为 resident，L36–38 为 offloaded，B 的这些层均为 offloaded。尾槽证据定位到生成端首次观测到的 main K/V 差异。更早的 hidden、Q、index K、历史 KV 读地址和注意力输出仍待区分。

原生重复 B1/B2 同样在生成 D161 的 L37/rank 0/row 0 首次分歧。两组对比 B1/B2 和 B1/D 的首条差异均为 125 字节，最大绝对差 0.125，RMS 0.021076807643433337。B2/D 的主 KV 则到生成 D204 逐字节相同，首次差异在生成 D205 的 L30/rank 0/row 7，最大绝对差 0.09375。B2/D 在 D192 的 probe 完全相同。D512 的 B1/B2 logits 最大绝对差 0.8359375，1 条 argmax 不同。B2/D 对应为 1.5537109375 和 2 条。D161 现象也发生于原生重复。D205 以后的候选差异仍需独立判断，原生重复结果不作为通过阈值。

## 选择位置、地址和归约

- 原生 swap 对 newest、hit、miss 均按原始选中 token 的下标写回物理槽。LRU、哈希插入和驱逐决定槽号。只要逻辑选择和 hot tag 各自唯一且映射正确，命中与驱逐顺序不会重排 attention 消费的逻辑位置。出现活跃位置缺失、重复选中项或重复 hot tag 时，这一推导失效，需查实际槽和所有权。 [固定 swap 内核](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/kernels/jit/csrc/kvcacheio/hisparse.cuh#L452-L723)
- D 的驻留分支跳过换入，读入 resident VMM 视图。L36 的两臂均走 offloaded，但可能带入 L35 的 hidden 差异。SM80 稀疏注意力按原始 TopK 位置分块，HiSparse 路径读取逐 token 物理槽，resident 路径按逻辑页或逐 token 映射寻址。有效位置均以 `pos < seq_len` 为界。地址分支属于不同的编译特化。其物理布局和 autotune 候选提供可检查的差异来源，目前没有选中配置或算子输出证实该来源。 [驻留和换入分支](../../runtime/elastic_device.py#L1027) [固定 SM80 decode 内核](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py#L173-L306)
- K-only index cache 独立于 main K/V。原生后端先存 main K/V 和 index K，再评分和选集。A100 评分按活跃 token 掩码加载，尾部无效位置零填充并将无效贡献置为负无穷，选择阶段按活跃 score 列扫描。源码未显示该请求在 D161 的正常尾部有读取未初始化值的必要条件。若实际活跃页表或写入行错误，掩码无法纠正。驻留融合写入选项也应以本次运行配置为准。 [固定后端](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/layers/attention/minimax_sparse_backend.py#L1627-L1647) [固定 index cache](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/mem_cache/memory_pool.py#L5741-L5848) [固定 score 内核](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/kernels/ops/attention/minimax_sparse/decode/flash_with_topk_idx.py#L179-L245) [驻留融合写入](../../runtime/elastic_device.py#L938)
- 每层的 attention、FFN 路由和专家输出都位于下一层 K/V 投影前。模型实现中共享专家使用备用 stream 时有双向依赖。若 B/B 同样分歧，仅凭这一现象不能归因于 MoE 归约。须结合实际 runner 和 collective，并找到相同输入、相同路由下的首个不同输出。 [固定模型路由及共享专家](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/models/minimax_m3.py#L606-L655) [固定层边界](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/models/minimax_m3.py#L1808-L1833)

## 最小区分证据

先对齐 B/B 与 B/D 首次分歧的生成步、rank、层和请求。若已有 D161 原始 probe，核对有序逻辑 TopK，并分别记录集合同异。仅有其他步的 TopK 一致无法覆盖 D161。若还需定位，最小证据沿 D161 的 L35–37 边界比较 attention 输入及输出、FFN 输入及输出、index Q/K 与有序逻辑 TopK。对于现有证据无法排除的换入错误，核对选中逻辑 token 到物理槽的顺序和活跃槽字节即可。跨臂物理槽号可不同。

## 量化 MoE 的可验证机制

- B14 teacher 启动日志识别到 checkpoint 声明 `mxfp8` 且专家为 NVFP4 packed，实际选择 `minimax_m3_nvfp4`。固定注册为 FusedMoE 装载 `MiniMaxM3Nvfp4MoE` 与 `CompressedTensorsFusedMoEMethod`。A100 走非 Blackwell 的 `MoeRunnerBackend.MARLIN`，将 NVFP4 权重重排为 W4A16，并将两个 GEMM 的全局反量化 scale 传给 runner。本地投影补丁仅拦截 `LinearBase`，专家仍走这条注册路径。通用 load-end `quant=mxfp8` 标签只反映 checkpoint 声明。 [固定 NVFP4 注册及 runner](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/layers/quantization/minimax_m3_nvfp4.py#L98-L218) [本地 SM80 分派](../../runtime/compat/minimax_sm80.py#L73)
- `fused_marlin_moe` 两段 GEMM 共同使用一个 atomic-add 开关。条件为 FP16 activation 或 SM ≥ 90，且排除 MXFP4 Marlin。故 A100 BF16 NVFP4 路径的浮点输出原子累加关闭，仍可做并行切片归约。两段 GEMM 都启用 FP32 归约，多个 CTA 参与时，内核按 `slice_idx` 等待整型锁并顺序累加 FP32 临时缓冲。该整数同步原子操作与无序浮点累加是不同操作。NVFP4 走通用 `moe_sum_reduce` 合并专家输出，MXFP4 专用向量化合并的证据不适用于此路径。 [融合 GEMM 与合并分支](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/layers/moe/fused_moe_triton/fused_marlin_moe.py#L197-L412) [切片归约与整数锁](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h#L1680-L1702)
- 即使全局 batch/shape 一致，路由也会改变各专家的实际工作量和权重。保留实际 activation dtype、两段 GEMM 发射形状和合并符号；比较同位置 hidden、router logits、所选专家 ID/权重，再比合并前后的专家输出。跨运行对比尚未定位 MoE 输入相同而输出不同的首个边界。
- cuBLAS 和 NCCL 保留为路径待证项。模型存在共享专家、融合层边界和跨 rank 归约选择。已有启动日志或 trace 能提供 GEMM 符号、实际 collective 类型、rank 顺序及库版本。仅在现有记录已打印时附上 cuBLAS workspace 配置与 NCCL algorithm/protocol/channel。配置或符号不同可以缩小排查范围，无法直接证明数值差异。最小顺序是先比相同输入下的 rank-local 输出，再比 collective 后输出，并检查当前层前后是否已经有分歧。 [固定模型层边界](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/srt/models/minimax_m3.py#L1765-L1833) [现有 Nsight 归类](../../benchmarks/nsys_engine_components.py)

## 核实实际 SM80 Triton 配置

固定源码的注意力 autotune 候选包含 `num_warps=4/8` 和 `num_stages=2/3/4/5`。这些值说明搜索空间。本次 B/D 旧运行既无对应的 Nsight 证据也未打印配置，实际选中值未知。 [固定 autotune 配置](https://github.com/sgl-project/sglang/blob/e7399a46f420d5903c3f2eddee74f0f9cfe68e11/python/sglang/kernels/ops/attention/minimax_sparse/decode/topk_sparse.py#L308-L371)

1. 有同次运行的 Nsight SQLite 时，用 `PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)` 核实字段，关联 `StringIds` 查 `gqa_share_sparse_decode_kernel_impl` 的 `blockX/Y/Z`，按 rank 和已记录的 NVTX/Graph 范围匹配发射。对于这个 SM80 标准 Triton CTA，线程积除 32 得到 warps。128 或 256 线程对应 4 或 8 warps。发射形状不能证明 `num_stages`。 [现有 Nsight 解析器](../../benchmarks/nsys_minimax_attention.py)
2. 有同次运行的 Triton 缓存时，在运行记录指定的 `TRITON_CACHE_DIR` 或默认 `~/.triton/cache` 查该内核编译元数据与 cubin，读取 `num_warps` 和 `num_stages`。多条编译缓存只证明候选被编译。用保存的最佳配置日志、选中记录或实际发射的等价标识做关联。不同 batch 或早期采样的缓存不能证明本次 D161 的配置。
3. 后续 TP8 各臂统一设置 `TRITON_PRINT_AUTOTUNING=1` 并保留启动日志。固定镜像的 `triton.runtime.autotuner` 在实际 autotune 完成时打印 `best_config`。缓存命中若未打印，仍需使用对应的保存结果或发射记录。打印不固定配置，也不额外插入 clean replay kernel。
