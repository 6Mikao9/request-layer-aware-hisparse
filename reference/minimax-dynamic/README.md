# MiniMax 动态 vLLM 参考源码

本目录是已实现代码的参考快照。引用时按源码路径定位逻辑，并使用 GLM 的布局和模型元数据重新接线。

- [Coordinator](runtime/vllm_dynamic_coordinator.py) 的压力升降档、回收安全、线性候选扫描、sealed 热槽需求与页备份。
- [Engine](runtime/vllm_dynamic_engine.py) 的 in-flight 记账和真实迁移边界排空。
- [Graph](runtime/vllm_dynamic_graph.py) 的按档位和 bucket 捕获与 replay。
- [Transfer](runtime/vllm_dynamic_transfer.py) 的 host → resident 恢复及各 rank 一致性。
- [Verified backing](benchmarks/vllm_verified_resident_backing.py)、[admission](benchmarks/vllm_hma_admission_boundary.py) 和 [wave connector](benchmarks/vllm_hma_wave_connector.py) 的导入、发布和读回证明。

主实验沿用 GLM 原生 gather。这里的 MiniMax 128-token 页、GQA head/writer 布局、GPU kernel 和具体的压力参数适用于各自环境，GLM 以真实 64-token MLA 页与 TP rank 绑定为准。
