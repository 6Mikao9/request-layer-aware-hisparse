from benchmarks.minimax_resident_ingress_probe import DIM, LAYERS, PAGE, _rows


def test_default_geometry_guards_pages_and_keeps_exact_tail():
    source, host_capacity = _rows(28_000, 17)
    target, device_capacity = _rows(28_000, 71)
    assert source != target
    for indices, capacity in ((source, host_capacity), (target, device_capacity)):
        assert len(indices) == len(set(indices)) == 28_000
        assert min(indices) >= PAGE and max(indices) < capacity
        assert 2 * LAYERS * capacity * DIM * 2 < 2 * 1024**3
        for start in range(0, len(indices), PAGE):
            page = indices[start:start + PAGE]
            assert page[0] % PAGE == 0
            assert page == list(range(page[0], page[0] + len(page)))
        assert len(indices[-96:]) == 96
        assert max(indices) + 1 < capacity
        assert any(b < a for a, b in zip(indices, indices[1:]))
