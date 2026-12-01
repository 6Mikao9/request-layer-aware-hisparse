"""Native r29 DeepSeek V4 same-TP file PD with canonical C4 and index records."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import tempfile

import torch


PINS = {
    "v1/core/hisparse_coordinator.py": "f47e9c869f4092867522df3d48a1d00ef5300e79a8a2ff11141625e295f7f94f",
    "distributed/kv_transfer/kv_connector/v1/hisparse/worker.py": "ea0165566e0a8fb9a923364cfd5edf5685adf3861c19c51d77cfa41e79f3ed1f",
    "models/deepseek_v4/common/ops/cache_utils.py": "246c60734dd34b91edabc667878806952d08ce3e13d5cc24483639a79e02a86a",
    "v1/attention/backends/mla/index_group.py": "c373790146221466a91de219024acbcdc38e960ffb408703e30b161f54a0f68d",
    "v1/worker/gpu/attn_utils.py": "e82918f41ac9378994b41342ecc308544e5390af27df4180a59ec93f1d306c0f",
    "models/deepseek_v4/attention.py": "94ded014a6fe635d5bb54455f3b6721d4c4c7e4d8baecbd10016e060962fc9f0",
    "models/deepseek_v4/compressor.py": "1f16e58c66ae52775663740a4e72cb2af76ec0b47e3a9c03b9aa7487d2b23f25",
    "models/deepseek_v4/sparse_mla.py": "22f20d31dfd04e6dbd8b55d19fe334531191e50d8f4ccf0387c115b516bd08cd",
    "v1/attention/backends/mla/compressor_utils.py": "e597a9294f350118c5dfa2d9584388c327bd2265f5079667881ac1e9e563cb24",
    "v1/attention/backends/mla/sparse_swa.py": "ffe7682bebc793bdb386503d888ec83f19f31c108b5da8878e8a69d8cf191e6c",
    "v1/core/kv_cache_utils.py": "36cc21acbf82211c51d520bafd20602b066d05bf22a509394d6f5953ded9e51f",
    "v1/core/single_type_kv_cache_manager.py": "687320e8a2309bdca8c3ba500bae1a4f78d4a70f9786380aca6fac901ac111f0",
    "v1/core/kv_cache_coordinator.py": "802988d929fc3ad0b973010a81118aa4ad249497ee212e2b3537dd2efbaacff3",
    "v1/kv_cache_interface.py": "6218ab06b1b2a433398ceff4894717f1bb6be68d85af2e01ad4339ff39b9b024",
    "v1/worker/gpu/block_table.py": "4d10c5c8634084d4bdc74069ca0c7e3358068f2d6808f59dc4247513a1b22e42",
    "v1/hisparse/runtime.py": "5ed03d3ee6155591bf58461b7f292cf8c2ead53f12444491f5949cedba5def7b",
}


@lru_cache(maxsize=1)
def check_source(root):
    for name, expected in PINS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("unrecognized V4 state ABI: " + name)


@dataclass(frozen=True)
class V4:
    ratios: tuple
    family = "dsv4"
    schema = "vllm-dsv4-native-pages-v2"

    @property
    def layers(self):
        return len(self.ratios)

    def keys(self):
        return [
            (role, i)
            for i, r in enumerate(self.ratios)
            for role in (
                ["swa"]
                + (["main", "state"] if r > 1 else [])
                + (["index", "index_state"] if r == 4 else [])
            )
        ]


def family(config):
    get = lambda k: config[k] if isinstance(config, dict) else getattr(config, k)
    layers = get("num_hidden_layers")
    ratios = tuple(get("compress_ratios")[:layers])
    if (
        len(ratios) != get("num_hidden_layers")
        or set(ratios) - {0, 1, 4, 128}
        or not {4, 128} <= set(ratios)
    ):
        raise ValueError("requires V4 Flash per-layer C4/C128 ratios")
    return V4(ratios)


def bytes_pages(t):
    if t.ndim < 2 or not t[0].is_contiguous() or not t.numel():
        raise ValueError("unsupported V4 native page strides")
    view = t.view(torch.uint8).view(t.shape[0], -1)
    if view.stride(1) != 1 or view.stride(0) < view.shape[1]:
        raise ValueError("overlapping V4 page storage")
    return view


def expanded(ids, logical, kernel):
    if logical % kernel:
        raise ValueError("incompatible V4 block geometry")
    split = logical // kernel
    return [block * split + s if block else 0 for block in ids for s in range(split)]


def mapping(ids, n, span, view, window=None, ratio=1, nullable=False):
    start = max(n - window + 1, 0) // span if window else 0
    end = ((n // ratio) * ratio + span - 1) // span
    selected = ids[start:end]
    if (
        len(selected) != max(0, end - start)
        or any(b < 0 or b >= len(view) for b in selected)
        or not nullable
        and 0 in selected
        or len(set(b for b in selected if b)) != sum(b != 0 for b in selected)
    ):
        raise ValueError("incomplete, invalid or aliased V4 page mapping")
    return selected


def model_names(w, geom):
    ctx = w.compilation_config.static_forward_context
    names = {}
    for name, module in ctx.items():
        if not hasattr(module, "swa_cache_layer") or not hasattr(
            module, "compress_ratio"
        ):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        if not match:
            raise ValueError("unknown native V4 layer")
        i = int(match[1])
        r = module.compress_ratio
        if i >= geom.layers or max(1, geom.ratios[i]) != r:
            raise ValueError("V4 physical layer mismatch")
        names[module.swa_cache_layer.prefix] = ("swa", i)
        if r > 1:
            names[name] = ("main", i)
            names[module.compressor.state_cache.prefix] = ("state", i)
        if r == 4:
            names[module.indexer.k_cache.prefix] = ("index", i)
            names[module.indexer.compressor.state_cache.prefix] = ("index_state", i)
    if len(names) != len(geom.keys()) or set(names.values()) != set(geom.keys()):
        raise ValueError("incomplete registered native model state")
    return names


def check_receiver(config):
    """The pinned V2 BF16 and packed HMA writers both replace the C4 state slot with a raw-token slot."""
    from benchmarks.vllm_dsv4_abi import enabled

    if enabled() and config.attention_config.hisparse_config is None:
        raise ValueError(
            "V4 Hybrid overlay requires native HiSparse enabled in the launch argv"
        )
    if config.attention_config.hisparse_config is not None:
        from benchmarks.vllm_dsv4_abi import enabled

        if enabled():
            return
        raise ValueError(
            "r29 DeepSeek V4 Hybrid PD unavailable: HiSparseResidentManager allocates a raw-token tail "
            "and the V2 HMA compressor writes raw scheduler slots instead of compressed C4 slots; "
            "packed FP8 additionally needs separate payload and scale gathers"
        )


def native(w, caches, n, *, idx=None, blocks=None):
    import vllm
    import os
    import sys
    if os.environ.get("VLLM_DSV4_PD_ABI") == "resident-sm80":
        from benchmarks.vllm_dsv4_abi import FLASH, RESIDENT_DIGEST
        if getattr(sys.modules.get(FLASH), "_v4_pd_abi_sha256", None) != RESIDENT_DIGEST:
            raise ValueError("resident SM80 worker loaded different attention")

    check_source(Path(vllm.__file__).resolve().parent)
    from vllm.v1.core.kv_cache_utils import (
        HISPARSE_RESIDENT_SUFFIX,
        _get_per_layer_spec,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
        _get_hisparse_cache,
    )

    geom = family(w.vllm_config.model_config.hf_text_config)
    hybrid = w.vllm_config.attention_config.hisparse_config is not None
    if idx is not None and hybrid:
        raise ValueError("V4 P requires fully resident native model")
    names = model_names(w, geom)
    found = {}
    hosts = {}
    schema = {}
    for group_id, g in enumerate(w.kv_cache_config.kv_cache_groups):
        role = g.role.value
        if role == "hisparse_hot":
            continue
        span = int(w.block_tables.kernel_block_sizes[group_id])
        for name in g.layer_names:
            spec = _get_per_layer_spec(g, name)
            if type(spec).__name__ == "HiSparseHotSpec":
                continue
            original = name.removesuffix(HISPARSE_RESIDENT_SUFFIX)
            if original not in names:
                raise ValueError("unknown V4 cache group " + name)
            kind, layer = names[original]
            ratio = geom.ratios[layer] if kind in ("main", "index") else 1
            logical = spec.block_size
            if role == "hisparse_source":
                if (kind, ratio) != ("main", 4):
                    raise ValueError("only C4 main may use HMA")
                if blocks is None:
                    raise ValueError(
                        "V4 P must run its fully resident native model without HiSparse"
                    )
                handle = _get_hisparse_cache(
                    w.compilation_config.static_forward_context, name
                )
                rt = handle.runtime
                t = rt.host_cache
                if t.dtype not in (torch.uint8, torch.bfloat16):
                    raise ValueError("unsupported C4 host dtype")
                width = 584 if t.dtype == torch.uint8 else 1024
                pages = bytes_pages(t)
                if pages.shape[1] != (span // 4) * width:
                    raise ValueError("C4 host page does not cover its physical states")
                slots = record_slots(
                    expanded(blocks[group_id], logical, span),
                    n,
                    span,
                    pages,
                    nullable=False,
                )
                hosts[layer] = (
                    pages,
                    slots,
                    span // 4,
                    bool(rt.shared_host_region is not None),
                )
                continue
            t = caches[name]
            pages = bytes_pages(t)
            if idx is not None:
                count = int(w.block_tables.num_blocks.np[group_id, idx])
                ids = w.block_tables.block_tables[group_id].gpu[idx, :count].tolist()
            else:
                ids = expanded(blocks[group_id], logical, span)
            is_c4 = (kind, ratio) == ("main", 4)
            packed = False
            if is_c4:
                attn = w.compilation_config.static_forward_context[original]
                fp8 = attn.kv_cache_torch_dtype == torch.uint8
                if not fp8 and attn.kv_cache_torch_dtype != torch.bfloat16:
                    raise ValueError("unsupported C4 precision")
                if fp8 and getattr(attn, "kv_cache_dtype", None) != "fp8_ds_mla":
                    raise ValueError("unknown packed C4 encoding")
                unit = 584 if fp8 else 1024
                if not hybrid:
                    if (
                        name != original
                        or spec.tokens_per_state != 4
                        or span % 4
                        or attn.kv_cache.data_ptr() != t.data_ptr()
                    ):
                        raise ValueError("V4 native C4 registration differs")
                    sub = span // 4
                    packed = fp8
                else:
                    if not name.endswith(HISPARSE_RESIDENT_SUFFIX):
                        raise ValueError("missing C4 resident view")
                    sub = span
                if pages.shape[1] != sub * unit:
                    raise ValueError("incompatible C4 state block size")
                slots = record_slots(ids, n, sub * 4, pages, nullable=hybrid)
                if hybrid:
                    boundary = (n - 1) // 4 // span
                    if boundary >= len(ids) or ids[boundary] <= 0:
                        raise ValueError(
                            "native HMA import allocated a raw-token tail instead of the live C4 state page"
                        )
            else:
                registered = w.compilation_config.static_forward_context[original]
                if registered.kv_cache.data_ptr() != t.data_ptr():
                    raise ValueError("unbound V4 state cache " + original)
                window = getattr(spec, "sliding_window", None)
                if (kind in ("swa", "state", "index_state")) != bool(window):
                    raise ValueError("V4 rolling window/spec mismatch")
                if kind in ("main", "index") and spec.tokens_per_state != ratio:
                    raise ValueError("V4 compression ratio differs from spec")
                if kind == "index":
                    unit = registered.head_dim
                    sub = span // 4
                    if (ratio != 4 or span % 4 or t.dtype != torch.uint8
                            or unit not in (68, 132) or pages.shape[1] != sub * unit):
                        raise ValueError("incompatible packed V4 index geometry")
                    packed = True
                    slots = record_slots(ids, n, span, pages, nullable=False)
                else:
                    slots = mapping(ids, n, span, pages, window=window, ratio=ratio)
                    unit = pages.shape[1]
                    sub = 1
            key = f"{kind}-{layer}"
            if key in found:
                raise ValueError("duplicate V4 region")
            found[key] = (pages, slots, sub, packed)
            schema[key] = [
                name,
                span,
                unit,
                str(t.dtype),
                list(t.shape[1:]),
                list(t.stride()[1:]),
            ]
            if is_c4:
                schema[key] = [original, "canonical-c4-v1", 4, 512, unit]
            elif kind == "index":
                schema[key] = [original, "canonical-index-v1", 4, unit]
    expected = {f"{k}-{i}" for k, i in geom.keys()}
    if set(found) != expected or (
        hybrid and set(hosts) != {i for i, r in enumerate(geom.ratios) if r == 4}
    ):
        raise ValueError("incomplete V4 HMA destination or model region")
    return (
        found,
        hosts,
        hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
    )


def record_slots(ids, n, span, pages, nullable):
    if span % 4:
        raise ValueError("non-integral C4 block")
    mapped = mapping(ids, n, span, pages, ratio=4, nullable=nullable)
    sub = span // 4
    return [
        mapped[t // sub] * sub + t % sub if mapped[t // sub] else -1
        for t in range(n // 4)
    ]


def chunks(region):
    pages, slots, sub = region[:3]
    width = pages.shape[1] // sub
    view = pages.view(pages.shape[0], sub, width)
    for off in range(0, len(slots), 64):
        ids = torch.tensor(slots[off : off + 64], device=pages.device, dtype=torch.long)
        mask = ids >= 0
        good = ids[mask]
        yield view, good // sub, good % sub, mask


def packed_parts(view):
    flat = view.view(view.shape[0], -1)
    page = view.shape[1]
    width = view.shape[2]
    payload = {584: 576, 132: 128, 68: 64}.get(width)
    if payload is None:
        raise ValueError("invalid V4 packed page")
    return flat[:, : page * payload].view(-1, page, payload), flat[:, page * payload :].view(
        -1, page, width - payload
    )


def read_chunk(view, p, s, packed):
    if not packed:
        return view[p, s]
    data, scales = packed_parts(view)
    return torch.cat((data[p, s], scales[p, s]), dim=1)


def write_chunk(view, p, s, values, packed):
    if packed:
        data, scales = packed_parts(view)
        data[p, s] = values[:, :data.shape[-1]]
        scales[p, s] = values[:, data.shape[-1]:]
    else:
        view[p, s] = values


def capture(root, ident, rank, regions, geom):
    from dataclasses import asdict

    ident.validate()
    if (
        rank not in range(ident.tp)
        or set(regions) != {f"{k}-{i}" for k, i in geom.keys()}
    ):
        raise ValueError(
            "V4 capture requires all origin layers and a native TP rank"
        )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = Path(tmp) / "shard"
        target.mkdir()
        meta = {}
        for key, reg in regions.items():
            h = hashlib.sha256()
            with (target / key).open("xb") as out:
                for view, p, s, mask in chunks(reg):
                    if not mask.all():
                        raise ValueError("P requires complete resident C4")
                    raw = (
                        read_chunk(view, p, s, len(reg) > 3 and reg[3])
                        .cpu()
                        .numpy()
                        .tobytes()
                    )
                    out.write(raw)
                    h.update(raw)
            meta[key] = [reg[0].shape[1] // reg[2], h.hexdigest()]
        (target / "receipt.json").write_text(
            json.dumps(
                dict(
                    schema=geom.schema, rank=rank, identity=asdict(ident), regions=meta
                )
            )
        )
        target.rename(root / f"rank-{rank}")


def restore(directory, ident, regions, hosts, rank, verify):
    from dataclasses import asdict

    ident.validate()
    receipt = json.loads((directory / "receipt.json").read_bytes())
    if (
        rank not in range(ident.tp)
        or receipt["identity"] != asdict(ident)
        or receipt["rank"] != rank
        or receipt["schema"] != V4.schema
        or set(receipt["regions"]) != set(regions)
    ):
        raise ValueError("V4 rank/identity/layout mismatch")
    for key, reg in regions.items():
        width, expected = receipt["regions"][key]
        if width != reg[0].shape[1] // reg[2]:
            raise ValueError("V4 page width mismatch")
        host = hosts.get(int(key.split("-")[1])) if key.startswith("main-") else None
        dest = [reg] + ([host] if host else [])
        if host and len(reg[1]) != len(host[1]):
            raise ValueError("C4 host/resident lengths differ")
        h = hashlib.sha256()
        with (directory / key).open("rb") as src:
            for groups in zip(*(chunks(x) for x in dest), strict=True):
                count = len(groups[0][3])
                raw = src.read(width * count)
                if len(raw) != width * count:
                    raise ValueError("short V4 state region")
                h.update(raw)
                saved = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(
                    count, width
                )
                for j, (v, p, s, m) in enumerate(groups):
                    values = saved[m.cpu()].to(v.device)
                    if verify:
                        if not torch.equal(
                            read_chunk(v, p, s, not j and len(reg) > 3 and reg[3]),
                            values,
                        ):
                            raise ValueError("V4 destination readback mismatch " + key)
                    elif not j or not host[3] or rank == 0:
                        write_chunk(v, p, s, values, not j and len(reg) > 3 and reg[3])
            if src.read(1) or h.hexdigest() != expected:
                raise ValueError("V4 source bytes differ")
