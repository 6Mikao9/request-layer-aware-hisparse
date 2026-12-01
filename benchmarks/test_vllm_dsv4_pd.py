from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from benchmarks import vllm_dsv4_pd as v
from benchmarks.vllm_hma_ssd import Identity


def test_model_enumerates_both_c4_compressors_and_c128_without_indexer():
    geom = v.family({"num_hidden_layers": 3, "compress_ratios": [0, 4, 128]})
    ctx = {}
    for i, ratio in enumerate(geom.ratios):
        name = f"model.layers.{i}.attention"
        m = NS(swa_cache_layer=NS(prefix=name + ".swa"), compress_ratio=max(1, ratio))
        if ratio > 1:
            m.compressor = NS(state_cache=NS(prefix=name + ".compress.state_cache"))
        if ratio == 4:
            m.indexer = NS(
                k_cache=NS(prefix=name + ".index"),
                compressor=NS(state_cache=NS(prefix=name + ".index.state_cache")),
            )
        ctx[name] = m
    assert set(
        v.model_names(
            NS(compilation_config=NS(static_forward_context=ctx)), geom
        ).values()
    ) == set(geom.keys())
    ctx.pop("model.layers.2.attention")
    with pytest.raises(ValueError):
        v.model_names(NS(compilation_config=NS(static_forward_context=ctx)), geom)


@pytest.mark.parametrize("n", [1, 3, 4, 63, 128, 259])
def test_partial_and_host_only_relocation(tmp_path, n):
    geom = v.V4((4, 128))
    identity = Identity("a" * 64, "b" * 64, "c" * 64, "d" * 64, n, 42)
    source = {}
    dest = {}
    for k, i in geom.keys():
        role = f"{k}-{i}"
        t = torch.randint(0, 255, (90, 32), dtype=torch.uint8)
        if role == "main-0":
            src = v.record_slots([2, 3, 4, 5, 6], n, 64, t, False)
            dst = v.record_slots([0, 0, 0, 0, 1], n, 64, t, True)
            sub = 16
        else:
            span = 16
            src = v.mapping(
                list(range(1, 40)),
                n,
                span,
                t,
                window=32 if k in ("swa", "state", "index_state") else None,
            )
            dst = [s + 23 for s in src]
            sub = 1
        source[role] = (t, src, sub)
        dest[role] = (torch.zeros_like(t), dst, sub)
    host = torch.zeros(90, 48, dtype=torch.uint8)[:, :32]
    slots = v.record_slots([11, 15, 13, 17, 16], n, 64, host, False)
    hosts = {0: (host, slots, 16, False)}
    v.capture(tmp_path, identity, 0, source, geom)
    v.restore(tmp_path / "rank-0", identity, dest, hosts, 0, False)
    v.restore(tmp_path / "rank-0", identity, dest, hosts, 0, True)
    if n >= 4:
        block, sub = divmod(slots[0], 16)
        host[block, sub * 2] ^= 1
        with pytest.raises(ValueError, match="readback"):
            v.restore(tmp_path / "rank-0", identity, dest, hosts, 0, True)
    with pytest.raises(ValueError, match="identity"):
        v.restore(
            tmp_path / "rank-0", replace(identity, first_token=43), dest, hosts, 0, True
        )


def test_window_null_pages_and_unresolved_live_state():
    pages = torch.zeros(8, 7)
    assert v.mapping([0, 0, 3, 4], 62, 16, pages, window=20) == [3, 4]
    with pytest.raises(ValueError):
        v.mapping([0, 0, 0, 4], 62, 16, pages, window=20)


import sys
from types import ModuleType


def rig(hybrid, packed=False):
    ratios = [1, 4, 128]
    ctx = {}
    groups = []
    spans = []
    caches = {}
    ids = []

    def group(name, t, role, span, spec):
        groups.append(NS(role=NS(value=role), kv_cache_spec=spec, layer_names=[name]))
        spans.append(span)
        caches[name] = t
        ids.append([3, 4, 5, 6, 7])

    for i, r in enumerate(ratios):
        base = f"model.layers.{i}.attn"
        m = NS(
            compress_ratio=r,
            kv_cache_torch_dtype=torch.uint8 if packed else torch.bfloat16,
            kv_cache_dtype="fp8_ds_mla" if packed else "bf16",
            kv_cache=None,
            indexer=None,
            compressor=None,
        )
        ctx[base] = m

        def side(suffix, window, ratio=1, dtype=torch.float32):
            name = base + suffix
            width = 132 if suffix == ".index" else 8
            t = torch.ones(12, 256 // ratio, width, dtype=dtype)
            layer = NS(prefix=name, kv_cache=t, head_dim=width)
            ctx[name] = layer
            group(
                name,
                t,
                "default",
                256,
                NS(block_size=256, sliding_window=window, tokens_per_state=ratio),
            )
            return layer

        m.swa_cache_layer = side(".swa", 128)
        if r > 1:
            m.compressor = NS(state_cache=side(".state", 8 if r == 4 else 128))
            if r == 4:
                m.indexer = NS(
                    k_cache=side(".index", None, 4, torch.uint8),
                    compressor=NS(state_cache=side(".indexstate", 8)),
                )
            if packed:
                main = torch.randint(0, 255, (12, 256 // r, 584), dtype=torch.uint8)
            else:
                main = torch.ones(12, 256 // r, 512, dtype=torch.bfloat16)
            m.kv_cache = main
            if hybrid and r == 4:
                m.hisparse_cache = NS(
                    runtime=NS(
                        host_cache=torch.zeros_like(main).view(12, -1),
                        shared_host_region=None,
                    )
                )
                group(
                    base,
                    m.kv_cache,
                    "hisparse_source",
                    256,
                    NS(block_size=256, tokens_per_state=4),
                )
                group(
                    base + ".hisparse_resident",
                    main.view(torch.uint8),
                    "default",
                    64,
                    NS(block_size=64),
                )
            else:
                group(
                    base, main, "default", 256, NS(block_size=256, tokens_per_state=r)
                )
    return (
        NS(
            vllm_config=NS(
                model_config=NS(
                    hf_text_config=dict(num_hidden_layers=3, compress_ratios=ratios)
                ),
                attention_config=NS(hisparse_config={} if hybrid else None),
            ),
            compilation_config=NS(static_forward_context=ctx),
            kv_cache_config=NS(kv_cache_groups=groups),
            block_tables=NS(
                kernel_block_sizes=spans,
                num_blocks=NS(np=torch.full((len(groups), 1), 5)),
                block_tables=[NS(gpu=torch.tensor([row])) for row in ids],
            ),
        ),
        caches,
        ids,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_bound_native_groups_and_incompatible_raw_tail(tmp_path, monkeypatch, packed):
    fake = ModuleType("vllm")
    fake.__file__ = str(tmp_path / "__init__.py")
    utils = NS(
        HISPARSE_RESIDENT_SUFFIX=".hisparse_resident",
        _get_per_layer_spec=lambda g, n: g.kv_cache_spec,
    )
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", utils)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker",
        NS(_get_hisparse_cache=lambda c, n: c[n].hisparse_cache),
    )
    monkeypatch.setattr(v, "check_source", lambda r: None)
    pw, pc, pi = rig(False, packed)
    dw, dc, di = rig(True, packed)
    src, _, layout = v.native(pw, pc, 259, idx=0)
    dst, hosts, target = v.native(dw, dc, 259, blocks=di)
    assert target == layout and len(src) == len(dst) == 9 and set(hosts) == {1}
    ident = Identity("1" * 64, "2" * 64, layout, "4" * 64, 259, 7)
    v.capture(tmp_path, ident, 0, src, v.V4((1, 4, 128)))
    v.restore(tmp_path / "rank-0", ident, dst, hosts, 0, False)
    v.restore(tmp_path / "rank-0", ident, dst, hosts, 0, True)
    if packed:
        pages, _, sub, _ = src["main-1"]
        hp, hs, hsub, _ = hosts[1]
        for i in (0, 17, 63):
            physical = hs[i]
            got = hp.view(hp.shape[0], hsub, 584)[physical // hsub, physical % hsub]
            assert torch.equal(got[:576], pages[3, i * 576 : (i + 1) * 576])
            assert torch.equal(
                got[576:], pages[3, sub * 576 + i * 8 : sub * 576 + (i + 1) * 8]
            )
    for i, g in enumerate(dw.kv_cache_config.kv_cache_groups):
        if g.layer_names[0].endswith(".hisparse_resident"):
            di[i] = [0, 0, 0, 0, 6]
    with pytest.raises(ValueError, match="raw-token tail"):
        v.native(dw, dc, 259, blocks=di)


@pytest.mark.parametrize("tp,rank", [(4, 3), (8, 0)])
def test_packed_fp8_resident_preserves_separate_scale_plane_and_page_stride(tmp_path, tp, rank):
    # Two states per page, 576 data bytes per state followed by eight scale bytes per state.
    geom = v.V4((4,))
    src = torch.zeros(6, 1200, dtype=torch.uint8)[:, :1168]
    src[3, :576] = 11
    src[3, 576:1152] = 22
    src[3, 1152:1160] = 31
    src[3, 1160:1168] = 45
    target = torch.full((6, 1248), 99, dtype=torch.uint8)
    ident = Identity("1" * 64, "2" * 64, "3" * 64, "4" * 64, 8, 11, tp)
    regions = {f"{k}-{i}": (src, [3], 1) for k, i in geom.keys()}
    with pytest.raises(ValueError, match="native TP rank"):
        v.capture(tmp_path, ident, tp, regions, geom)
    v.capture(
        tmp_path, ident, rank, regions, geom
    )
    dest = {f"{k}-{i}": (target[:, :1168], [2], 1) for k, i in geom.keys()}
    root = tmp_path / f"rank-{rank}"
    with pytest.raises(ValueError, match="identity"):
        v.restore(root, replace(ident, tp=12-tp), dest, {}, rank, False)
    v.restore(root, ident, dest, {}, rank, False)
    v.restore(root, ident, dest, {}, rank, True)
    assert torch.equal(target[2, :1168], src[3]) and (target[2, 1168:] == 99).all()


def test_r29_hybrid_writer_rejected_before_admission():
    with pytest.raises(ValueError, match="raw scheduler slots"):
        v.check_receiver(NS(attention_config=NS(hisparse_config={"enabled": True})))
    v.check_receiver(NS(attention_config=NS(hisparse_config=None)))


@pytest.mark.parametrize("payload", [64, 128])
def test_index_k_and_scale_repage_at_partial_boundary(payload):
    width = payload + 4
    source = torch.arange(4 * 3 * width).to(torch.uint8).reshape(4, 3, width)
    dest = torch.zeros(6, 2, width, dtype=torch.uint8)
    before = dest.clone()
    pages = torch.tensor([2, 2, 2, 1, 1])
    slots = torch.tensor([0, 1, 2, 0, 1])
    target_pages = torch.tensor([5, 5, 1, 1, 3])
    target_slots = torch.tensor([0, 1, 0, 1, 0])
    values = v.read_chunk(source, pages, slots, True)
    v.write_chunk(dest, target_pages, target_slots, values, True)
    for p, s, q, t in zip(pages, slots, target_pages, target_slots):
        a, b = source[p].flatten(), dest[q].flatten()
        assert torch.equal(a[s*payload:(s+1)*payload], b[t*payload:(t+1)*payload])
        assert torch.equal(a[3*payload+4*s:3*payload+4*s+4], b[2*payload+4*t:2*payload+4*t+4])
    assert torch.equal(dest[0], before[0])
