# GLM-5.3 动态卸载原型交接

## 当前状态

从私有源码包导出了 GLM 动态原型、CPU 测试和显式启用的 bootstrap。本次用导出的代码运行了 9 个 CPU 测试，覆盖策略、布局估算和模拟 coordinator。历史容器检查报告 CORE 分支与 manager hook 可安装。真实 GLM 双视图绑定、运行中升降档、按挡位 Graph replay、组合优化与 TP8 性能均待验收。

- [策略、布局与协调器](../../runtime/vllm_glm_dynamic_coordinator.py) 接上了部分 MiniMax 的 CPU 控制路径。
- [动态注册](../../runtime/vllm_glm_dynamic_registration.py) 目前用首档状态设置组级 `_glm_offloaded`。一个 follower 命中卸载名单时，同 owner 的整组可能被标成可卸载。需要实际 per-layer 双视图和按档路由，并验证 owner 常驻与 follower 卸载的混合组。
- [档位生成器](../../runtime/vllm_glm_dynamic_tiers.py) 与 [旧策略默认值](../../runtime/vllm_glm_dynamic_policy.py) 并存。当前九个非零档的候选表尾档为 S77，旧 CPU smoke 使用 S12→13。生产入口需要唯一冻结的档位表，S0 到全卸载端点以及真实档间往返都要验收。
- [侧流预取](glm53-side-prefetch-handoff-20261205.md) 已在独立的固定 S6 截断模型上验证 Graph4 和重叠。需要重新验证动态切档后的 owner 路由、CUDA 事件与 workspace 生命周期。
- [MiniMax 已实现路径的源码快照](../../reference/minimax-dynamic) 按原路径组织，供对照迁移。原型协调器中只有部分能力接线。尤其要对齐 CPU 候选页扫描与 admission helper 的实际版本。

可复跑的无 GPU 检查

```bash
python -m pytest -q runtime/test_vllm_glm_dynamic.py runtime/test_vllm_glm_dynamic_smoke.py
```

[vLLM bootstrap](../../benchmarks/vllm_glm_dynamic_bootstrap/sitecustomize.py) 是 opt-in 入口。生产 PR 要在固定 vLLM、A100 SM80 和 BF16 MLA KV 环境连接已授权的封存预填与 receiver 入口。权重、原始请求、逐 token 结果、镜像和实际启动路径由维护者在私有环境提供。公开分支携带源码和合成测试。
