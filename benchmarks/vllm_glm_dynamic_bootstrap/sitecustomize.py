"""Auto-install the GLM dynamic overlay for any process that sets the env."""
import os

if os.environ.get("VLLM_GLM_DYNAMIC_CONFIG") and not os.environ.get("VLLM_GLM_DYNAMIC_INSTALLED"):
    os.environ["VLLM_GLM_DYNAMIC_INSTALLED"] = "1"
    from runtime.vllm_glm_dynamic_overlay import install
    install()
