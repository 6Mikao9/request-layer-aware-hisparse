import json
from types import SimpleNamespace as NS
import pytest
from benchmarks.minimax_tp8_fixed_native_worker import Gate
from benchmarks.minimax_tp8_fixed_native import compare


def test_waits_before_native_update_until_all_prefill_outputs_ready():
    q = [NS(rid=str(i), output_ids=[i], origin_input_ids=[8] * i) for i in range(8)]
    g = Gate([r.rid for r in q])
    assert not g.allow(NS(reqs=q[:5]))
    q[-1].output_ids.clear()
    assert not g.allow(NS(reqs=q))
    q[-1].output_ids.append(7)
    assert g.allow(NS(reqs=q))
    assert g.ready == [(str(i), i, i) for i in range(8)]
    assert all(r.output_ids == [i] for i, r in enumerate(q))


def test_no_reorder_or_extra_decode():
    q = [NS(rid=str(i), output_ids=[i], origin_input_ids=[5]) for i in range(8)]
    with pytest.raises(ValueError, match="order"):
        Gate([r.rid for r in q]).allow(NS(reqs=q[::-1]))
    q[3].output_ids.append(9)
    with pytest.raises(ValueError, match="advanced"):
        Gate([r.rid for r in q]).allow(NS(reqs=q))


def test_keeps_boundary_and_all_suffix_differences(tmp_path):
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        rows = [dict(rid=str(i), output_ids=[2] * 513) for i in range(8)]
        if name == "b":
            for i in (0, 1, 82, 512):
                rows[0]["output_ids"][i] = 3
        (d / "private-client-outputs.json").write_text(json.dumps(rows))
    r = compare(tmp_path / "a", tmp_path / "b")
    assert r["0"] == dict(boundary_equal=False, different_D_ordinals=[1, 82, 512])
