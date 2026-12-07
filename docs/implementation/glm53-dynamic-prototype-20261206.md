# GLM-5.3 动态卸载原型交接

**此原型已升级为完整实现。请参考 [GLM-5.3 动态逐层卸载实现文档](glm53-dynamic-offload.md)。**

原文档内容已过时。以下引用的文件已删除或重写：

- `runtime/vllm_glm_dynamic_registration.py` → 被 `runtime/vllm_glm_dynamic_route.py` 替代
- `runtime/vllm_glm_dynamic_tiers.py` → 被 `runtime/vllm_glm_dynamic_manifest.py` 替代  
- `runtime/vllm_glm_dynamic_policy.py` → 重写，参数基于冻结 manifest
- `runtime/test_vllm_glm_dynamic.py` 和 `runtime/test_vllm_glm_dynamic_smoke.py` → 拆分为专项测试

新实现包含：
- 冻结 manifest 与 10 个真实档位
- 逐层 KV 布局重排（每层独立 resident/hot 组）
- 移植完整的 MiniMax 协调器
- 每档 CUDA Graph 捕获与路由
- TP8 真机入口、回执和验证器
- 73 项 CPU 测试

原型的关键问题（组级 offloaded 标记、owner 路由、混合组验证）已在实现中解决。
