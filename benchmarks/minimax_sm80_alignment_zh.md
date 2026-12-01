# MiniMax SM80 权重路径对齐

## 当前实测

TP4 每 rank 的注册 CUDA 模型存储经底层 storage 去重后，SGLang 为 **60.9758 GiB**，vLLM C 为 **58.5189 GiB**，相差 **2.4569 GiB**。两边加载日志的计数口径不同，这里采用同一存储审计口径。C 的 projection 实际选择 `ModelOptMxFp8LinearMethod` 和 `MarlinMxfp8LinearKernel`，以 packed int32 保存原 MXFP8 权重。SGLang 现有 SM80 兼容方法在加载后把 MXFP8 解量化为 BF16，并注销原 scale。公平比较应披露权重与实测 KV 池各自的字节预算。当前先保留原生自动配置作为主结果，再补匹配实际设备 KV 字节预算的 B16 对照。详见 [A100 实测汇总](../results/pr14-a100-20261129/README.md) 和 [SGLang SM80 兼容方法](../runtime/compat/minimax_sm80.py#L43)。

## 确认的阻塞

已安装 SGLang 的 Python 包装按激活 dtype JIT 编译 `gptq_marlin.cuh`。CUDA 代码从 scale 行数得到 `group_size=32` 并映射为 `group_blocks=2`，但 E4M3 权重只走 `BIGGROUP`，其中只有 `-1`、`8`。源中定义了 E8M0 类型，现有 GEMM 分派却缺少这条 E4M3、E8M0、group32 的路径。8-bit repack 只负责权重布局。Python 改 scale dtype 或换包装函数无法产生缺失的 CUDA 实例，把四组 scale 合并到 group128 会改变权重数学含义。

| 精确 SGLang 源码及行号 | SHA-256 |
| --- | --- |
| `kernels/ops/gemm/gptq_marlin.py:18–27` | `0541c20e8ad89299bfae0dfb1d409c3443afdcec1f942b64f16e97cb9ddbeb8b` |
| `kernels/jit/csrc/gemm/marlin/gptq_marlin.cuh:320–332,418,574,939–942` | `7dfaf0a55db17e5fe06416646a7e9c362dfbf023463618fc8c640351cf535200` |
| `kernels/jit/csrc/gemm/marlin/gptq_marlin_repack.cuh:291–332` | `8ca63d12780a3dc4db45bcf4f037bcef9a26665c661df365d071c07fdeefabf5` |
| `kernels/jit/include/sgl_kernel/scalar_type.hpp:308–309` | `62d8dfe91fa929adf3f99c44a70dc544da502cfe843d749119c5ee7203f8b2b6` |
| `srt/layers/linear.py:1759–1785` | `3ce31df0a8aab09ed8afa0ada8c0ce30ca207a748c02c3073d7f53648b9b7c3c` |

本地 vLLM 归档 `attention-port-v1` 的参考证据如下。部署时仍需核对 C 镜像的实际扩展及已注册算子。

| vLLM 归档源码及行号 | SHA-256 |
| --- | --- |
| `csrc/libtorch_stable/quantization/marlin/generate_kernels.py:111–119`，显式生成 BF16、E4M3、E8M0、group2 | `6418602e4de16637502a427fcddb5d2fc0e47855802b0c3048b4b0ca5fd95bd6` |
| `csrc/libtorch_stable/torch_bindings.cpp:85–99`，注册 GEMM 与 repack | `c74dcad6fa2aee443e476baf5cdc1712ea3af0b9dc8765977916b6682a7aa77c` |
| `vllm/model_executor/layers/quantization/utils/marlin_utils_fp8.py:394–509`，scale 排列、打包与 GEMM | `72c324a9de072e60c1f126ad3d5e7f077f6a8752590435e088634f798683d12a` |

## 两条迁移路线

1. **复用 C 已部署的 Marlin 扩展**。先取两端 Torch/CUDA ABI 和 C 扩展收据。在独立 SGL 测试进程内验证依赖可加载、`_C` 算子不存在注册冲突且 schema 一致，再接入确切的 GEMM 和 repack。保留 SGL 执行器、scheduler、KV 管理和 TP 通信。
2. **按 SGL 镜像 ABI 构建独立扩展**。若现有二进制无法复用，从固定的 C 源码构建 SM80 的 E8M0 GEMM 与 8-bit repack，只注册这两个算子到独立命名空间。锁定源哈希、编译参数和产物哈希。SGL 旧 Marlin 的 GEMM 分派及 scale 处理均需修改才能原地实现，独立扩展可把改动限制在两个入口。

两条路线共用一个线性适配器。复用 `Sm80Projection.create_weights` 和原来的 TP loader，严格检查原始 E4M3 `[N,K]`、uint8 `[N,K/32]`。在加载后与 C 一样按 tile 补齐并 repack，按 group32 排列 E8M0 scale，释放原始存储。首版维持 `use_mxfp8=False`，防止 SGL 原有 QKV 融合读到打包格式。GEMM 仅对本地 activation 补齐 K 并裁回逻辑 N，bias 只在 SGL 传入时相加，TP split 与 reduce 仍由原线性层执行。先验证实际 TP4 projection 和 shared MLP 形状的 eager/Graph 输出，再验证固定请求的完整续写、存储回执和性能。上线前保持当前兼容路径。

## 仅 CPU 的 ABI 取证

以下命令在两端相应容器内运行。C 设置 `VLLM_MARLIN_EXTENSION` 为其实际扩展路径，SGL 只记录 Torch ABI。归档的 Python 包装查询 `torch.ops._C`，扩展文件名可能包含 `_C_stable_libtorch`。

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import hashlib
import os
from pathlib import Path
import subprocess

import torch

print("Torch", torch.__version__, "CUDA build", torch.version.cuda,
      "CXX11 ABI", torch.compiled_with_cxx11_abi())
extension = os.environ.get("VLLM_MARLIN_EXTENSION")
if extension:
    path = Path(extension).resolve(strict=True)
    with path.open("rb") as handle:
        print("Extension", path, hashlib.file_digest(handle, "sha256").hexdigest())
    subprocess.run(["ldd", str(path)], check=True)
    torch.ops.load_library(str(path))
    for name in ("marlin_gemm", "gptq_marlin_repack"):
        print(torch._C._dispatch_find_schema_or_throw(f"_C::{name}", "").schema())
assert not torch.cuda.is_initialized()
PY
```

实际 C 使用 Torch `2.13.0+cu130`、CUDA 13.0、CXX11 ABI `True`。SGL 镜像使用 Torch `2.15.0.dev20261005+cu134`、CUDA 13.4、CXX11 ABI `True`。SGL 已通过 CPU 加载门槛，固定 SHA-256 `45e7c09451712a7a2dc3c732184c6cdc6588c0ee73dc776b52c181dad16429be` 的 C 扩展成功注册 GEMM 与 repack，schema 一致，CUDA 未初始化。私有回执 `alignment-cpuabi-ppnyb57u`。

## 单卡 projection 门槛

仅在单张已授权且可用的 A100 上运行。该门槛使用合成 E4M3/E8M0 权重，形状来自实测的五类 TP4 分片，另测一个需要 padding 且含 bias 的形状。B1/B8/B16 的 eager 与 SGL BF16 参考对比，Graph 用三份不同输入逐值核对 eager。C 的 scale、bias 排列来自 `marlin_utils.py:460–487`，E8M0 lane 排列来自 `marlin_utils_fp8.py:394–400`；`marlin_utils.py:408–433` 的 workspace 默认长度是一份 SM 数量。

```bash
HISPARSE_MINIMAX_SM80_MARLIN=1 CUDA_VISIBLE_DEVICES="${MARLIN_GATE_GPU:?set the authorized GPU number}" \
  python -m benchmarks.minimax_sm80_marlin_gate \
  --extension /path/to/_C_stable_libtorch.abi3.so --output /private/run/projection-gate.json
```

通过后仍需整模固定 cohort 的 512-token 续写对照和实测存储回执，再决定是否接入正式跑法。该门槛不执行 TP collective 或真实 checkpoint 加载。

## 整模型接入与当前边界

`minimax4-marlin-a16-x00_e5np` 已完成四卡真实模型加载、64 份导入核验和每 rank 512 步完整 CUDA Graph。四 rank 的注册模型存储均为 62,880,533,692 B；量化方法均实际包含 `Sm80MarlinProjection`，原 `Sm80Projection` 的 BF16 展开存储为零。该适配只更改投影及共享专家的执行和存储路径，不改变 checkpoint 的 E4M3/E8M0 数值或 group32 标度；int32 是打包容器，不是把这部分权重重新量化为 INT4。

`benchmarks.minimax_pd_steady` 支持显式 `--sm80-marlin-projections /absolute/path/to/_C_stable_libtorch.abi3.so`，供 A/B/D/E 共用。A 与独立原生参考保持 `benchmarks.minimax_resident` 入口；B/D/E 经 `runtime.launch` 选择该后端。未传参数时保持原 BF16 兼容路径。固定扩展 SHA、适配器源码 SHA、spawn worker 的请求身份都会检查。计划中的 backend 标签只是请求记录；整模加载后的量化类与底层 storage 审计才是实际采用该路径的证据。

可设 `HISPARSE_MODEL_STORAGE_DIR=/private/run/storage` 取得加载后每 rank 回执。钩子只读模型元数据，不调用 CUDA API、不同步、不在 decode 每步执行。性能测窗不包含加载和该次记录。

新 A16 客户端 TPOT 为 26.9347 ms/步，旧 BF16 A 为 27.2092 ms/步。两者只有 1/16 条完整续写逐 token 一致，且本轮使用旧 BF16 producer 的 KV；尚未完成独立同 Marlin 后端原生 prefill 续写验收。因此该结果验证了执行路径与存储，不能作为精度无损结论。新 B/D/E16 均已完成，与新 A16 的 16 条完整输出两两一致；D/E 全部 512 步常驻，分别为 27.0685 / 26.9702 ms/步。[整模公开回执](../results/pr14-a100-20261129/minimax-tp4-marlin-a16.json)
