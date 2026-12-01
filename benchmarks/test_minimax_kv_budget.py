"""CPU tests for the pinned SGLang byte-budget startup hook."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from benchmarks import minimax_kv_budget as budget


TARGET = 14_753_464_320


@pytest.fixture
def configurator(monkeypatch):
    path = Path(__file__).resolve().parents[1] / (
        "inspection/memory-source-audit-20261130/sglang/srt/mem_cache/kv_cache_configurator.py"
    )
    if not path.is_file():
        pytest.skip("requires pinned SGLang configurator source")
    cls, = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ClassDef) and node.name == "KVCacheConfigurator"]
    native, = [node for node in cls.body if isinstance(node, ast.FunctionDef)
               and node.name == "_resolve_memory_pool_config"]
    finalize = Mock(side_effect=lambda cfg: cfg)
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.pool_configurator",
                        NS(create_memory_pool_configurator=lambda _: NS(
                            finalize_with_max_running_requests=finalize)))
    scope = {"MemoryPoolConfig": object, "get_schedule": lambda: NS(mem_fraction_static=.96)}
    exec(compile(ast.Module(body=[native], type_ignores=[]), str(path), "exec"), scope)
    profile = Mock(return_value=TARGET + 1024)
    from_budget = Mock(side_effect=lambda _: NS(max_total_num_tokens=300_000))

    class Configurator:
        _resolve_memory_pool_config = scope[native.name]

        def _profile_available_bytes(self, original_memory):
            return profile(original_memory)

        def config_from_budget(self, nbytes):
            return from_budget(nbytes)

        def resolve_max_num_reqs(self, tokens):
            assert tokens == 300_000
            return 31

    parallel = NS(launch_world_size=4, world_group=NS(cpu_group=object()))
    dist = NS(get_world_size=Mock(return_value=4), all_gather_object=Mock())
    module = NS(KVCacheConfigurator=Configurator, get_parallel=lambda: parallel,
                torch=NS(distributed=dist))
    return module, profile, from_budget, finalize


def test_budget_uses_native_profile_config_and_finalize(configurator, caplog):
    module, profile, from_budget, finalize = configurator
    dist = module.torch.distributed
    dist.all_gather_object.side_effect = lambda out, local, *, group: out.__setitem__(
        slice(None), [local, (TARGET, TARGET, None), local, local]
    )
    with caplog.at_level("INFO", logger=budget.__name__):
        assert budget.install(TARGET, module=module)
        assert not budget.install(TARGET, module=module)
        result = module.KVCacheConfigurator()._resolve_memory_pool_config(73.0)
    profile.assert_called_once_with(73.0)
    from_budget.assert_called_once_with(TARGET)
    finalize.assert_called_once_with(result)
    assert result.max_running_requests == 31
    assert result.mem_fraction_static == .96
    assert "minimax_kv_budget_profile" in caplog.text
    assert "minimax_kv_budget_config" in caplog.text


@pytest.mark.parametrize("rejected", [
    (TARGET, TARGET - 1, None),
    (TARGET + 1, TARGET + 1024, None),
    (TARGET, None, "native profile rejected"),
])
def test_all_ranks_reject_short_or_different_peer(configurator, rejected):
    module, profile, from_budget, finalize = configurator
    module.torch.distributed.all_gather_object.side_effect = (
        lambda out, local, *, group: out.__setitem__(slice(None), [local, rejected, local, local])
    )
    assert budget.install(TARGET, module=module)
    with pytest.raises(RuntimeError, match="rejected by native profile"):
        module.KVCacheConfigurator()._resolve_memory_pool_config(73.0)
    profile.assert_called_once()
    from_budget.assert_not_called()
    finalize.assert_not_called()


def test_local_profile_refusal_participates_in_collective(configurator):
    module, profile, from_budget, _ = configurator
    profile.side_effect = ValueError("native negative budget")
    vote = module.torch.distributed.all_gather_object
    vote.side_effect = lambda out, local, *, group: out.__setitem__(
        slice(None), [(TARGET, TARGET, None), local, (TARGET, TARGET, None),
                      (TARGET, TARGET, None)]
    )
    assert budget.install(TARGET, module=module)
    with pytest.raises(RuntimeError, match="native negative budget"):
        module.KVCacheConfigurator()._resolve_memory_pool_config(73.0)
    assert vote.call_args.args[1] == (TARGET, None, "native negative budget")
    from_budget.assert_not_called()


def test_unset_env_leaves_native_untouched_and_rejects_invalid(monkeypatch):
    monkeypatch.delenv(budget.ENV, raising=False)
    assert not budget.install(module=object())
    monkeypatch.setenv(budget.ENV, "14.75")
    with pytest.raises(ValueError, match="decimal"):
        budget.install(module=object())


def test_record_only_preserves_native_results_and_has_no_vote(monkeypatch, caplog):
    monkeypatch.delenv(budget.ENV, raising=False)
    monkeypatch.setenv(budget.RECORD_ENV, "1")
    available = 1234567
    config = NS(max_total_num_tokens=768, max_running_requests=32, mem_fraction_static=.94)
    seen = []

    class Configurator:
        gpu_id = 6

        def _profile_available_bytes(self, original_memory):
            seen.append(("profile", original_memory))
            return available

        def _resolve_memory_pool_config(self, original_memory):
            seen.append(("resolve", original_memory))
            assert self._profile_available_bytes(original_memory) == available
            return config

    dist = NS(is_initialized=lambda: True, get_rank=lambda: 6, all_gather_object=Mock(),
              all_reduce=Mock())
    module = NS(KVCacheConfigurator=Configurator, torch=NS(distributed=dist),
                get_parallel=lambda: NS(launch_world_size=8))
    expected_input = object()
    with caplog.at_level("INFO", logger=budget.__name__):
        assert budget.install_record_only(module=module)
        assert not budget.install_record_only(module=module)
        assert not budget.install(module=module)
        assert Configurator()._resolve_memory_pool_config(expected_input) is config
    assert seen == [("resolve", expected_input), ("profile", expected_input)]
    dist.all_gather_object.assert_not_called()
    dist.all_reduce.assert_not_called()
    profile, resolved = (json.loads(log.message) for log in caplog.records)
    assert profile == dict(event="minimax_kv_profile_observed", local_cuda_device=6,
                           world_size=8, world_rank=6, profiled_bytes=available)
    assert resolved == dict(event="minimax_kv_pool_config_observed", local_cuda_device=6,
                            world_size=8, world_rank=6, max_total_num_tokens=768,
                            max_running_requests=32, mem_fraction_static=.94)
    with pytest.raises(ValueError, match="conflicts"):
        budget.install(TARGET, module=module)
    monkeypatch.delenv(budget.RECORD_ENV)
    with pytest.raises(RuntimeError, match="already installed"):
        budget.install(TARGET, module=module)


def test_record_noop_when_unset_and_conflict_refuses_before_import(monkeypatch):
    monkeypatch.delenv(budget.RECORD_ENV, raising=False)
    assert not budget.install_record_only(module=object())
    monkeypatch.setenv(budget.RECORD_ENV, "0")
    assert not budget.install_record_only(module=object())
    monkeypatch.setenv(budget.RECORD_ENV, "1")
    monkeypatch.setenv(budget.ENV, str(TARGET))
    with pytest.raises(ValueError, match="conflicts"):
        budget.install_record_only(module=object())
    with pytest.raises(ValueError, match="conflicts"):
        budget.install(module=object())
