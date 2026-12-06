"""Entry for launches that do not already put benchmarks/vllm_pd_probe first.

Only one sitecustomize runs per interpreter. This one runs the r29 PD probe
hooks, which install GLM dynamic tiers last when the manifest is set.
"""
import importlib.util
from pathlib import Path

_probe = Path(__file__).resolve().parents[1] / "vllm_pd_probe" / "sitecustomize.py"
_spec = importlib.util.spec_from_file_location("vllm_pd_probe_sitecustomize", _probe)
_spec.loader.exec_module(importlib.util.module_from_spec(_spec))
