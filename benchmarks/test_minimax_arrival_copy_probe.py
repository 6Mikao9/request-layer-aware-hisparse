from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks.minimax_arrival_copy_probe import ASYNC_RESTORE_SCOPE, run_geometry, wrap_restore


def test_ordered_runs_and_thresholds():
    rows = torch.cat((torch.arange(5000, 5000 + 10), torch.arange(1, 129),
                      torch.arange(2000, 2512), torch.arange(6000, 8048),
                      torch.tensor([4])))
    summary = run_geometry(rows)
    assert summary == dict(
        rows=2699, runs=5, longest_run=2048,
        rows_in_runs_at_least={"128": 2688, "512": 2560, "2048": 2048},
    )
    assert run_geometry(torch.tensor([42]))["longest_run"] == 1


@pytest.mark.parametrize("has_ticket", [False, True])
def test_restore_preserves_outcome_and_emits_only_geometry_metadata(has_ticket):
    emitted, calls = [], []
    source = object()
    timestamps = iter((10, 24))
    rows = torch.tensor([90, 91, 10, 11])

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        assert not emitted
        return source

    restore = wrap_restore(original, emitted.append, clock=lambda: next(timestamps))
    main = NS(k_buffer=[torch.empty(1)])
    args = (object(), {"rid": "private"}, 7, [15], main, object(), rows, object())
    kwargs = {"cpu_ticket": object()} if has_ticket else {}
    assert restore(*args, readback=False, **kwargs) is source
    assert calls == [(args, {"readback": False, **kwargs})]
    assert emitted == [dict(
        event="arrival_cpu_main_copy_probe", rank=7, readback=False,
        start_ns=10, end_ns=24, restore_host_wall_ns=14,
        timing_scope=(ASYNC_RESTORE_SCOPE if has_ticket else
                      "whole_restore_including_gpu_enqueue_validation_and_optional_readback"),
        rows=4, runs=2, longest_run=2,
        rows_in_runs_at_least={"128": 0, "512": 0, "2048": 0},
    )]
    assert rows.tolist() == [90, 91, 10, 11]


def test_non_cpu_routes_do_not_inspect_rows_or_record():
    cuda = NS(device=NS(type="cuda"))
    cpu = torch.tensor([0])
    def unexpected(_):
        raise AssertionError("unexpected diagnostic")

    restore = wrap_restore(lambda *_args, **_kwargs: 3, unexpected)
    assert restore(None, {}, 0, [], object(), None, cuda, None) == 3
    assert restore(None, {}, 0, [], NS(k_buffer=[cuda]), None, cpu, None) == 3
