"""Exercise the installed MiniMax fused index writer on dense and HMA storage."""

import argparse
import json


PAGE = 128
HEAD_DIM = 128
ROTARY_DIM = 64
PAGES = 3
HMA_PAGE_STRIDE = 1_966_080  # BF16 elements, 3,932,160 bytes.
SENTINEL = -64
# Hit page zero, two nonzero pages and a Graph padding slot. Keep main/index
# locations different to test that the two slot mappings are independent.
INDEX_SLOTS = (3, PAGE + 5, 2 * PAGE + 7, -1)
MAIN_SLOTS = (2 * PAGE + 2, 4, PAGE + 6, -1)
NQ, NKV, NIQ = 16, 1, 4


def run_case(torch, op, *, replay):
    dtype = torch.bfloat16
    device = "cuda"
    tokens = len(INDEX_SLOTS)
    width = (NQ + 2 * NKV + NIQ + 1) * HEAD_DIM
    generator = torch.Generator(device=device).manual_seed(29)

    def random(*shape):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    source = random(tokens, width)
    weights = [random(HEAD_DIM) * 0.1 for _ in range(4)]
    pos = torch.arange(tokens, device=device, dtype=torch.int64)
    theta = (pos[:, None].float() + 1) * torch.linspace(
        0.01, 0.5, ROTARY_DIM // 2, device=device
    )
    rope = torch.cat((theta.cos(), theta.sin()), dim=1).to(dtype)
    main_slots = torch.tensor(MAIN_SLOTS, device=device, dtype=torch.int64)
    index_slots = torch.tensor(INDEX_SLOTS, device=device, dtype=torch.int64)

    def fresh(stride):
        backing = torch.full((PAGES * stride,), SENTINEL, dtype=dtype, device=device)
        index = backing.as_strided((PAGES, PAGE, HEAD_DIM), (stride, HEAD_DIM, 1))
        main = torch.full((PAGES, NKV, PAGE, 2 * HEAD_DIM), SENTINEL,
                          dtype=dtype, device=device)
        return backing, index, main, source.clone(), random(tokens, NQ * HEAD_DIM), random(tokens, NIQ * HEAD_DIM)

    dense = fresh(PAGE * HEAD_DIM)
    gapped = fresh(HMA_PAGE_STRIDE)

    def launch(state):
        _, index, main, qkv, q, iq = state
        op(qkv, weights[0], weights[1], rope, pos, NQ, NKV, ROTARY_DIM, 1e-6,
           weights[2], weights[3], NIQ, main_slots, index_slots, main, index, PAGE,
           q, iq, "auto")

    if replay:
        # Warm on a side stream before capture. QKV is modified in place,
        # so restore the identical input and sentinels before the replay.
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            launch(dense)
            launch(gapped)
        torch.cuda.current_stream().wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(dense)
            launch(gapped)
        for backing, _, main, qkv, _, _ in (dense, gapped):
            backing.fill_(SENTINEL)
            main.fill_(SENTINEL)
            qkv.copy_(source)
        graph.replay()
    else:
        launch(dense)
        launch(gapped)
    torch.cuda.synchronize()

    expected_dense = torch.full_like(dense[1], SENTINEL)
    expected_main = torch.full_like(dense[2], SENTINEL)
    expected_gapped = torch.full_like(gapped[0], SENTINEL)
    splits = (NQ * HEAD_DIM, NKV * HEAD_DIM, NKV * HEAD_DIM, NIQ * HEAD_DIM, HEAD_DIM)
    _, k, v, _, ik = dense[3].split(splits, dim=-1)
    for token, (main_slot, index_slot) in enumerate(zip(MAIN_SLOTS, INDEX_SLOTS, strict=True)):
        if main_slot < 0:
            continue
        page, row = divmod(main_slot, PAGE)
        expected_main[page, :, row] = torch.cat((k[token].view(NKV, HEAD_DIM),
                                                v[token].view(NKV, HEAD_DIM)), dim=-1)
        page, row = divmod(index_slot, PAGE)
        expected_dense[page, row] = ik[token]
        address = page * HMA_PAGE_STRIDE + row * HEAD_DIM
        expected_gapped[address:address + HEAD_DIM] = ik[token]

    gaps = gapped[0].view(PAGES, HMA_PAGE_STRIDE)[:, PAGE * HEAD_DIM:]
    changed_guard = int((gaps != SENTINEL).sum().item())
    legacy_hits = 0
    for token, slot in enumerate(INDEX_SLOTS):
        if slot >= PAGE:
            flat_address = slot * HEAD_DIM
            legacy_hits += torch.equal(gapped[0][flat_address:flat_address + HEAD_DIM], ik[token])
    logical_index_exact = torch.equal(gapped[1], expected_dense)
    checks = {
        "dense_index_exact": torch.equal(dense[1], expected_dense),
        "main_exact_both_including_padding": all(torch.equal(item[2], expected_main)
                                                 for item in (dense, gapped)),
        "qkv_query_outputs_exact": all(torch.equal(x, y) for x, y in
                                        zip(dense[3:], gapped[3:], strict=True)),
        "logical_index_exact_including_padding": logical_index_exact,
        "gapped_storage_exact_including_guards": torch.equal(gapped[0], expected_gapped),
    }
    return {
        "mode": "cuda_graph" if replay else "eager",
        "checks": checks,
        "changed_guard_elements": changed_guard,
        "nonzero_page_writes_at_legacy_flat_address": legacy_hits,
        "reproduces_flat_stride_bug": all(list(checks.values())[:3])
        and not logical_index_exact and changed_guard == 2 * HEAD_DIM and legacy_hits == 2,
        "passes": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-bug", action="store_true",
                        help="succeed only if the installed kernel reproduces the flat-address bug")
    args = parser.parse_args()
    import torch
    from vllm import _custom_ops as ops

    cases = [run_case(torch, ops.fused_minimax_m3_qknorm_rope_kv_insert, replay=replay)
             for replay in (False, True)]
    print(json.dumps({
        "schema": "minimax-index-stride-gate-v1",
        "device": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "page_rows": PAGE, "index_head_dim": HEAD_DIM, "dtype": "bfloat16",
        "hma_page_stride_elements": HMA_PAGE_STRIDE,
        "heads": {"q": NQ, "kv": NKV, "index_q": NIQ},
        "cases": cases,
    }, indent=2))
    key = "reproduces_flat_stride_bug" if args.expect_bug else "passes"
    return 0 if all(case[key] for case in cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
