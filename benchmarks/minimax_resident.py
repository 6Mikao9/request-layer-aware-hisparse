"""TP4 file restoration into the ordinary TP4/TP8 MiniMax sparse attention pools."""
import hashlib
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace


PROJECTION_SPAWN_ENV = "_MM_RESIDENT_PROJECTION_SPAWN"
MARLIN_FLAG = "--sm80-marlin-projections"


def projection_request(extension):
    if extension is None:
        return dict(requested_projection_backend="bf16", marlin_extension_sha256=None)
    path = Path(extension).resolve(strict=True)
    if not path.is_file():
        raise ValueError("SM80 Marlin extension must be a file")
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return dict(requested_projection_backend="marlin", marlin_extension_sha256=digest)


def destination(scheduler, req):
    if scheduler.enable_hisparse or scheduler.hisparse_coordinator is not None:
        raise ValueError("resident receiver requires HiSparse disabled")
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    layers = list(range(60))
    if (pool._enable_hisparse or sorted(pool.index_k_layer_id_mapping) != layers or pool.index_kv_layer_id_mapping
            or pool.main_pool.head_num != 1 or pool.page_size != 128):
        raise ValueError("unsupported native MiniMax resident cache layout")
    slot, n = req.kv.req_pool_idx, len(req.origin_input_ids)
    table = scheduler.req_to_token_pool.req_to_token
    if not 0 <= slot < len(table) or not n <= table.shape[1]:
        raise ValueError("invalid native request slot or prompt size")
    rows = table[slot,:n].long()
    if (rows <= 0).any() or rows.unique().numel() != n:
        raise ValueError("padded or aliased resident destination")
    main = SimpleNamespace(k_buffer=[pool.get_key_buffer(i) for i in layers],
                           v_buffer=[pool.get_value_buffer(i) for i in layers])
    highest = int(rows.max())
    if any(highest >= len(cache) for i in layers
           for cache in (main.k_buffer[i], main.v_buffer[i], pool.get_index_k_buffer(i))):
        raise ValueError("destination exceeds allocated resident rows")
    return main, pool, rows


def commit(queue, dreq):
    import torch.distributed as dist
    from sglang.srt.disaggregation import file_handoff
    from sglang.srt.disaggregation.import_wave import entry
    s, req, rank = queue.scheduler, dreq.req, queue.tp_rank
    tp = int(os.environ.get("MM_STEADY_TP", "8"))
    if tp not in (4, 8) or dist.get_world_size(queue.gloo_group) != tp:
        raise ValueError("resident receiver TP group differs from the configured transport")
    try:
        e = entry(req.rid)
        path = Path(e["manifest"])
        raw = file_handoff.checked(path,e["sha"])
        m = json.loads(raw)
        ids = list(req.origin_input_ids)
        if (not queue.spec_algorithm.is_none() or dreq.is_rebootstrap or req.output_ids
                or req.return_sampling_mask or (req.return_logprob and req.logprob.top_logprobs_num)
                or not req.kv.kv_allocated_len == req.kv.kv_committed_len == len(ids) == e["length"]
                or file_handoff.sha((Path(s.model_config.model_path)/"config.json").read_bytes()) != m["model_config_sha256"]):
            raise ValueError("fresh resident preallocation and matching checkpoint required")
        main, pool, rows = destination(s,req)
        # restore verifies the source rank mapping, replicated index hashes, each
        # chunk of all 60 layers and bytewise readback at exactly these token rows.
        capsule_sha = os.environ.get("MM_TP8_NATIVE_SHA")
        if capsule_sha:
            if tp != 8:
                raise ValueError("TP8 native capsule cannot be restored on TP4")
            from benchmarks.minimax_native_tp8_capsule import restore
            token, lp = restore(Path(os.environ["MM_TP8_NATIVE_RESTORE"]), capsule_sha,
                                e, rank, ids, main, pool, rows)
        else:
            token, lp = file_handoff.restore(path.parent,m,rank,ids,main,pool,rows,rows)
        if token != e["first"]:
            raise ValueError("wave boundary differs from producer")
        state = (e["sha"], req.rid, len(ids), token, lp, capsule_sha)
        dest = Path(os.environ["MM_WAVE_EVENTS"])/req.rid
        dest.mkdir(exist_ok=True)
        with (dest/f"import-rank-{rank}.json").open("x") as f:
            json.dump(dict(rank=rank,manifest=e["sha"],rid_sha256=hashlib.sha256(req.rid.encode()).hexdigest(),
                           rows=len(ids),readback_layers=60,first_token=token, tp8_capsule_sha256=capsule_sha),f)
        status = (True,state)
    except Exception as error:
        status = (False,f"{type(error).__name__}: {error}")
    votes = [None]*dist.get_world_size(queue.gloo_group)
    dist.all_gather_object(votes,status,group=queue.gloo_group)
    if len(votes)!=tp or any(v!=votes[0] for v in votes) or not votes[0][0]:
        raise RuntimeError(f"resident import did not commit on TP{tp}: {[v[1] for v in votes if not v[0]]}")
    return token, lp


def kv_budget_request():
    from benchmarks.minimax_kv_budget import ENV, RECORD_ENV

    raw = os.environ.get(ENV)
    record = os.environ.get(RECORD_ENV, "0")
    if record not in ("0", "1"):
        raise ValueError(f"{RECORD_ENV} must be 0 or 1")
    if raw is None:
        return {"mode": "record-only" if record == "1" else "native"}
    if record == "1":
        raise ValueError("record-only KV profiling conflicts with the fixed KV byte budget")
    if not raw.isascii() or not raw.isdecimal() or int(raw) <= 0:
        raise ValueError(f"{ENV} requires a positive decimal byte count")
    return {"mode": "fixed", "target_bytes": int(raw)}


def install_projection(extension=None):
    from runtime import launch
    from benchmarks import minimax_kv_budget

    budget = kv_budget_request()
    if os.environ.get("HISPARSE_MODEL_STORAGE_DIR"):
        from benchmarks.model_storage_post_load import install_import_hook
        install_import_hook()
    compat = Path(launch.__file__).with_name("compat")
    pins = {"minimax_sm80.py": launch.SM80_SHA256}
    if extension is not None:
        pins["minimax_sm80_marlin.py"] = launch.SM80_MARLIN_SHA256
    for name, expected in pins.items():
        if hashlib.sha256((compat / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected MiniMax SM80 projection source {name}")
    if budget["mode"] == "fixed":
        minimax_kv_budget.install(budget["target_bytes"])
    elif budget["mode"] == "record-only":
        minimax_kv_budget.install_record_only()
    logging.getLogger(__name__).info("minimax_resident_kv_budget_request %s", json.dumps(budget))
    if extension is None:
        from runtime.compat import minimax_sm80
        os.environ[launch.SM80_ENV]="1"
        minimax_sm80.install()
    else:
        from runtime.compat.minimax_sm80_marlin_install import install
        install(extension)
    if os.environ.get("MM_TP8_NATIVE_CAPTURE"):
        from benchmarks.minimax_native_tp8_capsule import install_capture
        install_capture()


def install_spawned_projection():
    frozen = json.loads(os.environ[PROJECTION_SPAWN_ENV])
    extension = frozen["extension"]
    if (extension is not None and (type(extension) is not str or not Path(extension).is_absolute())
            or projection_request(extension) != frozen["request"]):
        raise ValueError("resident worker projection differs from the frozen parent request")
    if kv_budget_request() != frozen["kv_budget"]:
        raise ValueError("resident worker KV budget differs from the frozen parent request")
    install_projection(extension)


def main(argv=None):
    import argparse
    import multiprocessing
    if PROJECTION_SPAWN_ENV in os.environ:
        raise ValueError("resident launcher received an ambient worker projection request")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(MARLIN_FLAG, type=Path)
    options, upstream = parser.parse_known_args(argv)
    if any(arg.partition("=")[0] in ("--enable-hisparse", "--hisparse-config") for arg in upstream):
        raise ValueError("ordinary resident launcher received HiSparse arguments")
    extension = options.sm80_marlin_projections
    if extension is not None:
        extension = str(extension.resolve(strict=True))
    frozen = dict(extension=extension, request=projection_request(extension), kv_budget=kv_budget_request())
    method = multiprocessing.get_start_method(allow_none=True)
    if method is None:
        multiprocessing.set_start_method("spawn")
    elif method != "spawn":
        raise RuntimeError("resident launcher requires multiprocessing spawn")
    os.environ[PROJECTION_SPAWN_ENV] = json.dumps(frozen)
    try:
        install_projection(extension)
        from sglang.srt.entrypoints.http_server import launch_server
        from sglang.srt.server_args import prepare_server_args
        launch_server(prepare_server_args(upstream))
    finally:
        os.environ.pop(PROJECTION_SPAWN_ENV, None)


if __name__ == "__mp_main__":
    install_spawned_projection()
elif __name__ == "__main__":
    main()
