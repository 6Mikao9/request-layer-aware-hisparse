# vLLM MiniMax 接手备忘（2026-12-01）

**旧 C31 的 37.27 ms 不进入比较表。** 空块 sentinel 和逐步误清热缓存分别已有修正。此后仍发现多条请求在同一步的 60 层选集完全相同、跨 rank 也相同，近零 miss 无法代表正常执行。对照的原生 SGLang D1 样本每 rank 有 54–60 种逐层选集。31 条跨框架请求只有 15 条 P 边界相同，现有回执不能直接作为同前缀逐项对比。第 3、16 条适合优先定位，仍须证明输入 KV 和实际消费前缀一致。见 [历史问题与数据](../../results/pr14-a100-20261129/open-questions-answers-20261130-zh.md) 和 [选集抽查](../../results/pr14-a100-20261129/minimax-selector-cross-framework-diagnostic.json)。

固定 CUDA 源码 `fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu:486,488` 在 BF16 和 FP8 分支均以 `index_cache + slot * head_dim` 寻址，把 HMA 的跨页 gap 当成连续内存。工具按逻辑页和页内坐标计算偏移，用运行时 stride 推导实际地址并保留算子接口与主 KV 寻址。原始源 SHA-256 为 `0ba581500c30844b55de482386715ec5e1bbe9dcb09c174b221d50fa205f6b86`，修补后为 `cd2b9d9985ac17a062b24ade10b2542b5f156dd783dfeefe39e8806ce22b806d`。修补后的扩展已完成 SM80 编译及 CPU 加载验证。真实 CUDA 回归和整模正确性仍待验证。 [补丁生成器](../../benchmarks/vllm_minimax_index_stride_fix.py) · [GPU 回归入口](../../benchmarks/vllm_minimax_index_stride_gate.py)

## 最短构建路径

本地归档 `attention-port-v1` 的 `CMakeLists.txt:442,1204` 将此 CUDA 单元编入 `_C_stable_libtorch`，`csrc/libtorch_stable/torch_bindings.cpp:510,804–805,1125` 定义 schema 并注册 CUDA implementation。先在实际 C 镜像固定 checkout 核对这两个构建锚点及源 SHA。重链接工具替换现有扩展内的单个 writer 对象。同 namespace 注册第二个 CUDA implementation 会改变 dispatch，不能作为透明替换。

2026-12-01 只读回执确认自有容器 `hisparse-build-minimax-20261127` 存在增量缓存。镜像 ID 为 `c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1`，`/workspace/vllm-src` 的 writer 仍为原始 SHA。包内与 `build/temp.linux-x86_64-cpython-312` 内的扩展均为 `45e7c09451712a7a2dc3c732184c6cdc6588c0ee73dc776b52c181dad16429be`（139,621,920 B），也是 SGL Marlin 对照借用的库。另有 `build/lib.linux-x86_64-cpython-312` 里的同名产物（SHA 前缀 `37e813`，139,616,136 B）。实际构建以只读方式挂载原 source/build，沿用 `/workspace/vllm-src` 绝对路径；原安装和 Marlin 借用库保持原始 SHA。

缓存回执为 `RelWithDebInfo`、`/usr/local/cuda/bin/nvcc`、`/usr/bin/c++`、`CMAKE_CUDA_ARCHITECTURES=75`。完整 Ninja 命令已确认 writer 实际带 `-gencode arch=compute_80,code=sm_80`。新旧镜像中 Torch 的 `version.py`、`ScalarType.h` 以及 `nvcc`、`g++` 文件的 SHA 均一致。

本次使用 [单对象重链接工具](../../benchmarks/vllm_minimax_writer_relink.py)。保留的 `built-v1` 编译失败，因为新增 `-I` 让 `attention/dtype_fp8.cuh` 找到了 `libtorch_stable/torch_utils.h`。v2 仅复制 `csrc`，沿用原目录层级和 include 顺序，成功编译 SM80 writer 并重链接旧对象。新扩展位于私有 `BASE/vllm-writer-relink-20261201T0147/built-v2`，SHA-256 为 `99e6c411f6697ec5658e5038c7bfe44a5f5edc79f32e72f9f72f113ae2b9b8cf`。

独立容器的首次 CPU 加载因缺少 `libcuda` 失败，已保留该回执。只读挂载宿主 `libcuda.so.580.178.04` 后，Torch `2.13.0+cu130` 的 `torch.ops.load_library` 成功加载新扩展并注册 `_C::fused_minimax_m3_qknorm_rope_kv_insert`。容器未暴露 GPU，`cuda_initialized=false`。后续 A100 gate 仍需在实际进程中记录扩展加载路径和 SHA。若以后缺少可复用对象，在私有镜像中重建原配置的 `_C_stable_libtorch` 目标，保留其他扩展。 [现有 ABI 回执](../../benchmarks/minimax_sm80_alignment_zh.md)

## 正确性与性能顺序

1. 同一 A100 镜像先用旧扩展运行 `python -m benchmarks.vllm_minimax_index_stride_gate --expect-bug`，再用新扩展运行去掉该参数的命令。脚本验证连续/gapped BF16 布局的合法逻辑写入、guard 区域及 eager/CUDA Graph。通过后再跑整模；FP8 路径需独立与实际使用场景对应的验证。
2. 先做同一 vLLM 栈的 teacher forcing。用同一可信逻辑 KV 和真实消费前缀，把正常连续/index writer 路径作为对照，复核 gapped HMA 的 mixed/resident 路径。核对全词表 logits、TP rank 覆盖、全部实际 sparse 层与请求；最大绝对 logits 误差不超过 `1e-3`、argmax 一致，同栈优先要求 bitwise。严格比较有序的逻辑 Top-K，在 selector 输出与 attention 实际消费分别采集，不能用物理 slot 或仅用 selector 数据替代后者；报告后续 step 并覆盖跨页和 slot 复用。联合门槛已有离线实现，vLLM 采集和资格接线待做。 [联合门槛](../../benchmarks/topk_parity_gate.md)
3. 跨引擎控制用于比较 vLLM 和 SGLang 的方法性能。需另验证同模型、量化、TP、输入/KV/实际 teacher 前缀、batch、Graph、overlap、KV 字节预算和测量窗口；已有跨引擎自由生成输出或仅 P 边界相同不能补足该证据。若不能建立共享、可验证的数值对照，分别报告两套引擎的同栈正确性与诊断，不将 C 当成正式跨引擎速度基线。C24/C31 clean 重跑排在联合门槛之后，随结果保留实际 Graph、batch、miss 和搬运证据；候选 gather 内核与正确性修复分别验证。

本地复核涵盖固定源码补丁、logits 和 Top-K 门槛，15 项 CPU 测试及 18 项子测试通过。已完成上述私有 SM80 构建和 CPU 加载，GPU gate 和整模 Top-K、logits 测试仍待运行。

**2026-12-01 更新：** 第 1、2 步已在 A100 GPU 0–3 完成。kernel gate 中旧扩展复现 bug、新扩展在 BF16/FP8 的 eager 与 CUDA Graph 下通过；adapter Bug 5/6 修复通过 GPU gate；32 条 P 胶囊重生成后无全零或非有限 index 文件。同栈 teacher forcing（B=4、16 步、CUDA Graph）中 host 臂与 resident 臂的全词表 logits 逐比特一致，`index_selected` 和 `attention_consumed` 两处有序 Top-K 均零差异。第 3 步跨引擎对照尚未开始。 [聚合回执](../../results/vllm-minimax-fix-20261201/README.md)
