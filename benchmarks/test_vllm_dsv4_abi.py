
import torch

from benchmarks.vllm_dsv4_abi_ops import (
    canonical_gather,
    c4_store_scratch,
    scatter_c4,
    build_c4_mirrors,
)
from benchmarks.vllm_dsv4_pd import read_chunk, write_chunk, record_slots


def test_fp8_three_pages_noncontiguous_ids_partial_tail_and_next_quartet():
    # Five records cover a partial third native page. Make every scale distinct,
    # preserve the eighth non-numeric scale byte and use different BF16 RoPE.
    unit = 584
    src = torch.zeros(12, 2, unit, dtype=torch.uint8)
    phys = [8, 4, 6]
    canonical = []
    for i in range(5):
        row = torch.zeros(unit, dtype=torch.uint8)
        row[:448] = [0x38, 0x40, 0xB8, 0x38, 0x40][i]
        row[448:576] = torch.full((64,), float(i + 1), dtype=torch.bfloat16).view(
            torch.uint8
        )
        row[576:584] = torch.arange(125 + i, 133 + i, dtype=torch.uint8)
        canonical.append(row)
        flat = src[phys[i // 2]].view(-1)
        off = i % 2
        flat[off * 576 : (off + 1) * 576] = row[:576]
        flat[1152 + off * 8 : 1160 + off * 8] = row[576:]
    idx = torch.tensor(record_slots(phys, 23, 8, src, False))
    saved = read_chunk(src, idx // 2, idx % 2, True)
    assert torch.equal(saved, torch.stack(canonical))
    backing = torch.full((9, 3 * unit + 96), 211, dtype=torch.uint8)
    hot = backing[:, : 3 * unit].view(9, 3, unit)
    physical = torch.tensor([13, 14, 15, 16, 17])
    write_chunk(hot, physical // 3, physical % 3, saved, False)
    decoded = canonical_gather(hot, physical[None], 3)
    for i, base in enumerate([1.0, 2.0, -1.0, 1.0, 2.0]):
        expected = torch.tensor(
            [base * 2 ** (125 + i + j - 127) for j in range(7)]
        ).repeat_interleave(64)
        assert torch.equal(decoded[0, i, :448], expected)
        assert torch.equal(decoded[0, i, 448:], torch.full((64,), float(i + 1)))
    # New record closes e.g. at absolute position 23; nonclosing/padded lanes
    # must not modify row zero. Scratch simulates the native one-state page.
    slots = torch.tensor([-1, 18, -1])
    scratch, mapped = c4_store_scratch(hot, slots, 4)
    assert mapped.tolist() == [-1, 1, -1, -1]
    scratch[1, 0] = canonical[1]
    scatter_c4(scratch, slots, hot)
    assert torch.equal(hot[6, 0], canonical[1])
    assert (hot[0] == 211).all() and (backing[:, 3 * unit :] == 211).all()
    assert torch.equal(
        canonical_gather(hot, torch.tensor([[18]]), 3)[0, 0], decoded[0, 1]
    )


def test_row_mirror_uses_completed_records_across_page():
    from types import SimpleNamespace as N

    class Coordinator:
        resident_managers = (N(block_size=256),)

        def _build_native_c4_mirrors(self, spans):
            assert self.resident_managers[0].block_size == 64
            return list(spans)

    c = Coordinator()
    assert build_c4_mirrors(c, [("a", 254, 8), ("b", 260, 3), ("c", 263, 1)]) == [
        ("a", 63, 2),
        ("b", 65, 0),
        ("c", 65, 1),
    ]
    assert c.resident_managers[0].block_size == 256


def test_inspect_and_loader_see_generated_source(monkeypatch, tmp_path):
    import importlib
    import inspect
    import sys
    from benchmarks import vllm_dsv4_abi as abi

    name = "_abi_jit_source_fixture"
    (tmp_path / f"{name}.py").write_text("def kernel(a,b):\n    return a+b\n")
    generated = "def kernel(a,new,b):\n    return a+new+b\n"
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(abi.FILES, name, "stub.py")
    monkeypatch.setattr(abi, "patched", lambda name, raw: generated)
    monkeypatch.setattr(sys, "meta_path", [abi.Finder(), *sys.meta_path])
    try:
        module = importlib.import_module(name)
        assert list(inspect.signature(module.kernel).parameters) == ["a", "new", "b"]
        assert inspect.getsource(module.kernel) == generated
        assert module.__loader__.get_source(name) == generated
        assert (
            module.kernel.__code__.co_filename
            == module.__file__
            == module.__spec__.origin
        )
    finally:
        sys.modules.pop(name, None)
