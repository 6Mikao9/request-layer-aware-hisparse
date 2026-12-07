"""Publish complete MiniMax host pages proven by the staged TP4 importer."""
from hashlib import sha256
import json
import logging
import os
from pathlib import Path


ENV = "VLLM_HMA_VERIFIED_RESIDENT_BACKING"
DECODE_BOUNDARY_ENV = "VLLM_HMA_PUBLISH_BACKING_AT_DECODE_BOUNDARY"
RECEIPT = "verified_resident_host_backing"
PAGE = 128
LAYERS = 60
TP = 4
LOG = logging.getLogger("vllm.hisparse.verified_resident_backing")


def table_witness(block_ids, tokens):
    count = (tokens + PAGE - 1) // PAGE
    blocks = list(block_ids[:count])
    if (len(blocks) != count or any(type(block) is not int or block <= 0 for block in blocks)
            or len(set(blocks)) != count):
        raise ValueError("verified resident import needs exclusive non-null host slots")
    return dict(layers=LAYERS, block_size=PAGE, tokens=tokens,
                table_sha256=sha256(json.dumps(blocks, separators=(",", ":")).encode()).hexdigest())


def publisher(scheduler, offered, *, native_dispatch, persistent, plain_resident, point_root=None):
    deferred = os.environ.get(DECODE_BOUNDARY_ENV) == "1"
    if os.environ.get(ENV) != "1":
        if deferred:
            raise ValueError("decode-boundary publication requires verified resident backing")
        return None
    mode = ("dynamic" if os.environ.get("VLLM_DYNAMIC_LAYER_CONFIG") else
            "compact" if os.environ.get("VLLM_MINIMAX_COMPACT_PD_MANIFEST") else None)
    if (not native_dispatch or plain_resident or mode is None
            or not isinstance(offered, dict) or not offered):
        raise ValueError("verified resident backing requires the staged MiniMax TP4 native wave")
    boot_root = Path(os.environ["VLLM_HMA_SSD_D_OUT"]).resolve()
    if persistent:
        if point_root is None:
            raise ValueError("persistent verified resident backing requires the current point directory")
        root = Path(point_root).resolve()
        if root.parent != boot_root or not root.is_dir():
            raise ValueError("persistent verified resident backing point is outside the wave root")
    elif point_root is not None:
        raise ValueError("fixed-wave verified resident backing uses the wave root")
    else:
        root = boot_root
    offered = dict(offered)
    manager = scheduler.kv_cache_manager
    coordinator = manager.hisparse_coordinator
    if deferred and manager.enable_caching is not False:
        raise ValueError("decode-boundary publication requires prefix caching disabled")
    if (not coordinator.has_host_cache or coordinator.pages_per_host_block != 1
            or coordinator.host_group_id != 0 or not coordinator.resident_managers
            or any(manager.block_size != PAGE for manager in coordinator.resident_managers)):
        raise ValueError("verified resident backing requires one complete host page per block")
    if mode == "compact" and deferred and len(manager.block_pools) != 1:
        raise ValueError("compact Hybrid publication requires its native shared GPU block pool")

    # Claims are point-local and each request may consume its receipts once.
    claims = {}
    pending = {}
    flushed = False
    policy = "decode_boundary" if deferred else "on_promotion"

    def live_witness(rid, tokens):
        blocks = coordinator.host_manager.req_to_blocks.get(rid, ())
        return table_witness([0 if block.is_null else block.block_id for block in blocks], tokens)

    def validate_state(rid, tokens):
        state = coordinator.request_states.get(rid)
        if state is not None and (state.pending_pages or any(page >= tokens // PAGE for page in state.valid_pages)):
            raise ValueError("resident backing would overwrite pending or newer page evidence")

    def verify(request, key, placement):
        if placement != "native-resident":
            return None  # The native host-import path already publishes its pages.
        rid = request.request_id
        if key not in offered or rid in claims or (deferred and flushed):
            raise ValueError("resident backing receipt is outside the active cohort or already claimed")
        tokens = offered[key]
        if (request.hisparse_host_import or request.hisparse_host_import_pending
                or request.num_computed_tokens != tokens):
            raise ValueError("resident backing publication is outside the verified import boundary")
        witness = live_witness(rid, tokens)
        name = sha256(rid.encode()).hexdigest()[:20]
        for rank in range(TP):
            row = json.loads((root/f"import-{name}-{rank}.json").read_text(encoding="utf8"))
            if (row["ok"] is not True or row["staged_admission"] is not True
                    or (row["rank"], row["world_size"], row["key"], row["tokens"],
                        row["placement_path"], row["import_placement"]) != (
                        rank, TP, key, tokens, "native-resident", "auto")
                    or row.get(RECEIPT) != witness):
                raise ValueError("resident backing requires matching verified host storage on every rank")
        validate_state(rid, tokens)
        claims[rid] = (request, witness)
        return witness

    def publish_now(request, witness):
        tokens = witness["tokens"]
        coordinator.complete_host_import(request.request_id, tokens)
        LOG.info("%s", json.dumps(dict(event="verified_resident_backing_published", mode=mode,
                                       publication_policy=policy, full_host_pages=tokens // PAGE,
                                       **({"point": root.name} if persistent else {}))))

    def publish(request, witness):
        if witness is None:
            return
        rid = request.request_id
        claim = claims.get(rid)
        if claim is None or claim[0] is not request or claim[1] is not witness:
            raise ValueError("resident backing publication requires its unconsumed receipt claim")
        claims[rid] = None
        if deferred:
            pending[rid] = request, witness
        else:
            publish_now(request, witness)

    def flush(verified):
        nonlocal flushed
        if not deferred or flushed:
            return
        for rid, (request, witness) in pending.items():
            if (rid not in verified or scheduler.requests.get(rid) is not request
                    or request.hisparse_host_import or request.hisparse_host_import_pending
                    or live_witness(rid, witness["tokens"]) != witness):
                raise ValueError("deferred resident backing no longer matches the verified host table")
            validate_state(rid, witness["tokens"])
        if any(claim is not None for claim in claims.values()):
            raise ValueError("deferred resident backing still has unconsumed receipt claims")
        # Compact Hybrid keeps the native coordinator and shared scheduler pool.
        pool = coordinator._pool if mode == "dynamic" else manager.block_pools[0]
        free_before = pool.get_num_free_blocks()
        for request, witness in pending.values():
            publish_now(request, witness)
        free_after = pool.get_num_free_blocks()
        if free_after != free_before:
            raise ValueError("deferred resident publication changed the GPU pool free blocks")
        route = (dict(epoch=coordinator.policy.epoch, S=coordinator.policy.active_layers,
                      offload_layers=sorted(coordinator.route_layers)) if mode == "dynamic" else {})
        LOG.info("%s", json.dumps(dict(
            event="verified_resident_backing_decode_boundary", mode=mode, publication_policy=policy,
            free_blocks_before=free_before,
            free_blocks_after=free_after, requests=len(pending),
            full_host_pages=sum(witness["tokens"] // PAGE for _, witness in pending.values()),
            **route, **({"point": root.name} if persistent else {}),
        )))
        pending.clear()
        flushed = True

    return verify, publish, flush
