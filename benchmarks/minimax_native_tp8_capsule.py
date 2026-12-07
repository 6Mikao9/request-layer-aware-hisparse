"""TP8 MiniMax native prefill capture and same-rank resident restore for a paired continuation."""

import hashlib
import json
import math
import os
from pathlib import Path

import torch


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def compact(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def put(path, data):
    with path.open("xb") as f:
        f.write(data)


def checked(path, sha):
    data = path.read_bytes()
    if digest(data) != sha:
        raise ValueError("changed private TP8 file " + path.name)
    return data


def slices(rids, prefixes, counts, total):
    if (
        len(rids) != len(prefixes)
        or len(rids) != len(counts)
        or len(set(rids)) != len(rids)
    ):
        raise ValueError("invalid native extend batch")
    offset = 0
    for rid, prefix, count in zip(rids, prefixes, counts):
        if prefix < 0 or count <= 0:
            raise ValueError("invalid native extend span")
        yield rid, int(prefix), slice(offset, offset + int(count))
        offset += int(count)
    if offset != total:
        raise ValueError("native extend rows include padding or mixed decode")


def record(runner, batch, root, wanted):
    import torch.distributed as dist

    rank = dist.get_rank()
    pool = runner.token_to_kv_pool
    if (
        dist.get_world_size() != 8
        or runner.dtype != torch.bfloat16
        or type(pool).__name__ != "MiniMaxSparseKVPool"
        or pool._enable_hisparse
        or pool.page_size != 128
        or pool.main_pool.head_num != 1
        or sorted(pool.index_k_layer_id_mapping) != list(range(60))
        or pool.index_kv_layer_id_mapping
    ):
        raise ValueError("invalid native TP8 MiniMax worker or KV geometry")
    loc = batch.out_cache_loc.reshape(-1).long()
    ids = batch.input_ids.reshape(-1)
    if len(ids) != len(loc):
        raise ValueError("native input and output locations differ")
    requests = list(
        slices(
            batch.rids,
            batch.extend_prefix_lens_cpu,
            batch.extend_seq_lens_cpu,
            len(loc),
        )
    )
    for rid, prefix, sl in requests:
        if rid not in wanted:
            continue
        rows = loc[sl]
        count = len(rows)
        if int(rows.min()) <= 0 or rows.unique().numel() != count:
            raise ValueError("invalid native capture rows")
        path = root / digest(rid.encode()) / str(rank) / str(prefix)
        path.mkdir(parents=True, exist_ok=False)
        files = []
        for layer in range(60):
            parts = []
            for getter in (
                pool.get_key_buffer,
                pool.get_value_buffer,
                pool.get_index_k_buffer,
            ):
                part = getter(layer).index_select(0, rows)
                if part.shape != (count, 1, 128) or part.dtype != torch.bfloat16:
                    raise ValueError("unexpected MiniMax KV shape or dtype")
                parts.append(part)
            raw = (
                torch.stack(parts)
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            put(path / str(layer), raw)
            files.append(digest(raw))
        put(
            path / "receipt",
            compact(
                dict(
                    rank=rank,
                    rid=rid,
                    prefix=prefix,
                    count=count,
                    input_sha=digest(compact(ids[sl].tolist())),
                    files=files,
                    dtype=str(runner.dtype),
                    extend_counts=[end.stop - end.start for _, _, end in requests],
                )
            ),
        )


def install_capture():
    from sglang.srt.model_executor.model_runner import ModelRunner

    root = Path(os.environ["MM_TP8_NATIVE_CAPTURE"])
    wanted = set(json.loads((root / "targets.json").read_bytes()))
    original = ModelRunner.forward

    def forward(self, forward_batch, *args, **kwargs):
        result = original(self, forward_batch, *args, **kwargs)
        b = forward_batch
        if b.forward_mode.is_extend() and wanted.intersection(b.rids or ()):
            record(self, b, root, wanted)
        return result

    ModelRunner.forward = forward


def seal(root, entries, inputs, responses, identity):
    manifest = dict(schema="minimax-native-tp8-v1", identity=identity, requests={})
    for e, ids, response in zip(entries, inputs, responses, strict=True):
        rid = e["rid"]
        tokens = response["output_ids"]
        lp = response["meta_info"]["output_token_logprobs"][0]
        if (
            response["meta_info"]["id"] != rid
            or len(tokens) != 513
            or lp[1] != tokens[0]
            or not math.isfinite(lp[0])
        ):
            raise ValueError("missing TP8 boundary or complete native reference")
        ranks = []
        for rank in range(8):
            cursor = 0
            chunks = []
            while cursor < len(ids):
                path = root / digest(rid.encode()) / str(rank) / str(cursor) / "receipt"
                raw = path.read_bytes()
                r = json.loads(raw)
                n = r["count"]
                if (
                    r["rank"] != rank
                    or r["rid"] != rid
                    or r["prefix"] != cursor
                    or not 0 < n <= len(ids) - cursor
                    or r["dtype"] != "torch.bfloat16"
                    or len(r["files"]) != 60
                    or r["input_sha"] != digest(compact(ids[cursor : cursor + n]))
                ):
                    raise ValueError("incomplete or foreign TP8 capture")
                chunks.append([cursor, n, digest(raw)])
                cursor += n
            ranks.append(chunks)
        manifest["requests"][rid] = dict(
            input_sha=digest(compact(ids)),
            first=tokens[0],
            boundary_logprob=lp[0],
            suffix_sha=digest(compact(tokens[1:])),
            selector_manifest=e["sha"],
            ranks=ranks,
        )
    raw = compact(manifest)
    put(root / "manifest.json", raw)
    return digest(raw)


def restore(root, manifest_sha, entry, rank, ids, main, pool, rows, index_rows=None):
    if index_rows is None:
        index_rows = rows
    for ix, minimum in ((rows, 0), (index_rows, 1)):
        if (
            ix.ndim != 1
            or len(ix) != len(ids)
            or ix.unique().numel() != len(ids)
            or int(ix.min()) < minimum
        ):
            raise ValueError("invalid native main or index destination")
    manifest = json.loads(checked(root / "manifest.json", manifest_sha))
    rid = entry["rid"]
    m = manifest["requests"][rid]
    if (
        not 0 <= rank < 8
        or manifest["schema"] != "minimax-native-tp8-v1"
        or m["input_sha"] != digest(compact(ids))
        or m["selector_manifest"] != entry["sha"]
        or len(m["ranks"]) != 8
    ):
        raise ValueError("different TP8 checkpoint cohort or input")
    cursor = 0
    for start, n, receipt_sha in m["ranks"][rank]:
        path = root / digest(rid.encode()) / str(rank) / str(start)
        r = json.loads(checked(path / "receipt", receipt_sha))
        if (
            cursor != start
            or (r["rank"], r["rid"], r["prefix"], r["count"]) != (rank, rid, start, n)
            or n <= 0
            or start + n > len(ids)
            or r["input_sha"] != digest(compact(ids[start : start + n]))
        ):
            raise ValueError("different native TP8 rank or token order")
        for layer in range(60):
            raw = checked(path / str(layer), r["files"][layer])
            source = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(
                3, n, 1, 128
            )
            for src, dst, locations in zip(
                source,
                (
                    main.k_buffer[layer],
                    main.v_buffer[layer],
                    pool.get_index_k_buffer(layer),
                ),
                (rows, rows, index_rows),
            ):
                if dst.dtype != src.dtype or dst.shape[1:] != src.shape[1:]:
                    raise ValueError(
                        "TP8 consumer has different native cache dtype or shape"
                    )
                i = locations[start : start + n].to(device=dst.device, dtype=torch.long)
                dst.index_copy_(0, i, src.to(dst.device))
                actual = dst.index_select(0, i).cpu().contiguous().view(torch.uint8)
                if not torch.equal(actual, src.view(torch.uint8)):
                    raise ValueError("TP8 same-rank readback mismatch")
        cursor += n
    if cursor != len(ids):
        raise ValueError("missing final partial page")
    return m["first"], m["boundary_logprob"]


def restore_hisparse(entry, rank, ids, host, pool, host_rows, index_rows):
    return restore(
        Path(os.environ["MM_TP8_NATIVE_RESTORE"]),
        os.environ["MM_TP8_NATIVE_SHA"],
        entry,
        rank,
        ids,
        host,
        pool,
        host_rows,
        index_rows,
    )


def patch_hisparse(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if (
        digest(raw)
        != "14f72e2919b575ec24e944883a044782b735a26dc58bc16087811355f6275749"
    ):
        raise ValueError("unknown native MiniMax HiSparse import worker")
    src = raw.decode()
    for old, new in (
        (
            "        token,lp=restore(root,m,rank,ids,",
            "        from benchmarks.minimax_native_tp8_capsule import restore_hisparse\n        token,lp=restore_hisparse(e,rank,ids,",
        ),
        (
            "first_token=token),f)",
            "first_token=token,tp8_capsule_sha256=os.environ['MM_TP8_NATIVE_SHA']),f)",
        ),
        (
            'state=(e["sha"],q.rid,n,token,lp)',
            "state=(e[\"sha\"],q.rid,n,token,lp,os.environ['MM_TP8_NATIVE_SHA'])",
        ),
    ):
        if src.count(old) != 1:
            raise ValueError("changed HiSparse commit boundary")
        src = src.replace(old, new)
    compile(src, str(path), "exec")
    if digest(src.encode()) != "a72b5337e5dcc53c139186490a1b01ebdf15ff7e614b03641594eb9dae4336f1":
        raise ValueError("same-TP8 HiSparse receiver differs from the registered overlay")
    path.write_bytes(src.encode())


def verify_resident_history(kv, requests):
    from runtime.elastic_kv import RESIDENT

    layers = [i for i, mode in enumerate(kv.mode) if mode == RESIDENT]
    total = 0
    for req in requests:
        slot = req.kv.req_pool_idx
        n = len(req.origin_input_ids)
        for start in range(0, n, 2048):
            end = min(n, start + 2048)
            logical = kv.c.req_to_token_pool.req_to_token[slot, start:end].long()
            host = kv.c.req_to_host_pool[slot, start:end].long().cpu()
            if int(logical.min()) <= 0 or int(host.min()) < 0:
                raise ValueError("missing logical or host row in resident import")
            for i in layers:
                dst = logical + kv.hot_offset[i]
                for gpu, cpu in (
                    (kv.rows.k[i], kv.rows.host.k_buffer[i]),
                    (kv.rows.v[i], kv.rows.host.v_buffer[i]),
                ):
                    actual = gpu[dst].contiguous().view(torch.uint8).cpu()
                    if not torch.equal(
                        actual, cpu[host].contiguous().view(torch.uint8)
                    ):
                        raise ValueError(
                            "same-TP8 resident import differs from verified host rows"
                        )
        total += n
    return dict(
        layers=[kv.layers[i] for i in layers],
        prompt_rows=total,
        compared_kv_rows=2 * len(layers) * total,
    )
