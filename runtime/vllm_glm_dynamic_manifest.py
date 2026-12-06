"""Frozen GLM-5.3 dynamic per-layer offload manifest.

One versioned file fixes the checkpoint selector topology, the unload order,
the pressure tiers and their layer masks, the initial tier, the pressure
thresholds and the feature switches. Launch passes the file SHA-256; receipts
quote the canonical content digest.
"""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from runtime.vllm_layer_policy import reverse_shared_followers_order

SCHEMA = "glm53-dynamic-manifest-v1"
MISS_SCHEMA = "glm53-owner-miss-v1"
PLAN_SCHEMA = "glm53-dynamic-force-plan-v1"
ENV = "VLLM_GLM_DYNAMIC_CONFIG"
SHA_ENV = "VLLM_GLM_DYNAMIC_CONFIG_SHA256"
PLAN_ENV = "VLLM_GLM_DYNAMIC_FORCE_PLAN"
PLAN_SHA_ENV = "VLLM_GLM_DYNAMIC_FORCE_PLAN_SHA256"
RECEIPTS_ENV = "VLLM_GLM_DYNAMIC_RECEIPTS"

LAYERS = 78
OWNERS = 21
FOLLOWERS = 57
PAGE_TOKENS = 64
MAIN_ROW_BYTES = 1152
INDEX_ROW_BYTES = 132
MAIN_PAGE_BYTES = PAGE_TOKENS * MAIN_ROW_BYTES
INDEX_PAGE_BYTES = PAGE_TOKENS * INDEX_ROW_BYTES
INDEX_OWNERS_PER_BLOCK = MAIN_PAGE_BYTES // INDEX_PAGE_BYTES
RETAINED_TAIL_PAGES = 2  # the pinned resident manager never reclaims the last two pages
DEFAULT_TIERS = (0, 12, 24, 36, 48, 57, 63, 69, 74, 78)
# MiniMax reclaim margin: 128 blocks of five 64 KiB layer pages. The GLM default
# keeps the same bytes in one-layer 72 KiB blocks and is a calibration start.
MINIMAX_MARGIN_BYTES = 128 * 5 * 65536
INDEX_BLOCKS_PER_PAGE = math.ceil(OWNERS / INDEX_OWNERS_PER_BLOCK)
FOLLOWER_RULE = "farthest-first by depth, equal depths by descending layer ID"
# One S0 page crossing of a C9 batch allocates 9 * (78 + 3) blocks; the reserve
# keeps one crossing free and restoring keeps two.
DEFAULT_CONCURRENCY = 9
DEFAULT_THRESHOLDS = dict(dwell_steps=16,
                          low_watermark_blocks=2 * DEFAULT_CONCURRENCY * (LAYERS + INDEX_BLOCKS_PER_PAGE),
                          reserve_blocks=DEFAULT_CONCURRENCY * (LAYERS + INDEX_BLOCKS_PER_PAGE),
                          max_up_tiers=2)
DEFAULT_SWITCHES = dict(
    hold_tier=False,
    per_tier_graphs=True,
    cross_layer_prefetch=True,
    active_reclaim_inflight_native=True,
    restore_count_short_circuit=True,
    candidate_page_linear_scan=True,
    exact_sealed_hot_demand=True,
    active_reclaim_batch_margin_blocks=math.ceil(MINIMAX_MARGIN_BYTES / MAIN_PAGE_BYTES),
    sealed_decode_margin_blocks=0,
    sealed_decode_page_fence=True,
    sealed_decode_prewarm_requests=3,
    sealed_decode_backup_pages=8,
    verified_resident_backing=True,
    decode_boundary_publication=True,
)
DEFAULT_GEOMETRY = dict(tp_size=8, page_tokens=PAGE_TOKENS, main_row_bytes=MAIN_ROW_BYTES,
                        index_row_bytes=INDEX_ROW_BYTES, device_buffer_size=4096,
                        block_stride_bytes=MAIN_PAGE_BYTES, index_owners_per_block=INDEX_OWNERS_PER_BLOCK)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _strict_int(value, name, *, low=0, high=None):
    if type(value) is not int or value < low or (high is not None and value > high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class Topology:
    """Selector owner of every physical layer; owners produce the step's Top-K."""

    owners: tuple[int, ...]

    def __post_init__(self):
        owners = self.owners
        if (len(owners) != LAYERS or any(type(o) is not int for o in owners) or owners[0] != 0
                or any(not 0 <= o <= layer or owners[o] != o for layer, o in enumerate(owners))
                or any(b < a for a, b in zip(owners, owners[1:]))):
            raise ValueError("owners must map 78 layers to earlier index-producing layers")
        groups = self.groups
        sizes = sorted(len(group) for group in groups)
        if len(groups) != OWNERS or sizes != [1, 1] + [4] * 19:
            raise ValueError("GLM-5.3 needs 21 owners: 19 with three followers and two standalone")

    @property
    def leaders(self):
        return tuple(layer for layer, owner in enumerate(self.owners) if owner == layer)

    @property
    def groups(self):
        groups = {}
        for layer, owner in enumerate(self.owners):
            groups.setdefault(owner, []).append(layer)
        return tuple(tuple(groups[owner]) for owner in sorted(groups))

    @property
    def followers(self):
        return tuple(layer for layer, owner in enumerate(self.owners) if owner != layer)


def _value(config, key, default=None):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def topology_from_config(config):
    """Derive owners from the checkpoint like the pinned DSA attention constructor."""
    text = _value(config, "text_config")
    if text is not None and _value(config, "num_hidden_layers") is None:
        config = text
    dims = tuple(_value(config, key) for key in
                 ("num_hidden_layers", "kv_lora_rank", "qk_rope_head_dim", "index_head_dim", "index_topk"))
    if dims != (LAYERS, 512, 64, 128, 2048):
        raise ValueError(f"GLM-5.3 dynamic offload requires 78 MLA 512+64 layers with 2048 Top-K, got {dims}")
    if _value(config, "model_type") not in (None, "glm_moe_dsa"):
        raise ValueError("GLM-5.3 dynamic offload requires the glm_moe_dsa checkpoint")
    skips = []
    pattern = _value(config, "index_topk_pattern")
    freq = _value(config, "index_topk_freq", 1)
    offset = _value(config, "index_skip_topk_offset", 2)
    if type(freq) is not int or freq < 1 or type(offset) is not int:
        raise ValueError("invalid index_topk_freq or index_skip_topk_offset")
    for layer in range(LAYERS):
        if pattern is None:
            skips.append(max(layer - offset + 1, 0) % freq != 0)
        else:
            skips.append(layer < len(pattern) and pattern[layer] == "S")
    types = _value(config, "indexer_types")
    if types is not None:
        if (not isinstance(types, (list, tuple)) or len(types) != LAYERS
                or set(types) - {"full", "shared"}):
            raise ValueError("invalid checkpoint indexer_types")
        typed = [kind == "shared" for kind in types]
        explicit = pattern is not None or "index_topk_freq" in (config if isinstance(config, dict) else vars(config))
        if explicit and typed != skips:
            raise ValueError("indexer_types disagree with the checkpoint Top-K pattern")
        skips = typed
    owners = []
    for layer, skip in enumerate(skips):
        if skip and not owners:
            raise ValueError("layer 0 must produce its own index")
        owners.append(owners[-1] if skip else layer)
    return Topology(tuple(owners))


def follower_order(topology):
    """Farthest follower first inside a group; equal depths by descending layer ID."""
    return reverse_shared_followers_order([list(group) for group in topology.groups], layer_count=LAYERS)


def load_owner_miss(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique)
    if (type(data) is not dict or data.get("schema") != MISS_SCHEMA
            or set(data) != {"schema", "metric", "source", "owners"}
            or type(data["metric"]) is not str or type(data["source"]) is not str
            or type(data["owners"]) is not dict):
        raise ValueError("owner miss table needs schema, metric, source and owners")
    rates = {}
    for key, rate in data["owners"].items():
        if (not key.isdigit() or type(rate) not in (int, float)
                or not 0 <= rate <= 1 or not math.isfinite(rate)):
            raise ValueError("owner miss rates must map layer IDs to rates in [0, 1]")
        rates[int(key)] = float(rate)
    source = dict(kind="measured", metric=data["metric"], source=data["source"],
                  path=Path(path).name, sha256=sha256(raw).hexdigest())
    return rates, source


def owner_order(topology, rates=None):
    """Ascending pre-measured miss rate; equal rates by ascending layer ID."""
    leaders = topology.leaders
    if rates is None:
        return tuple(leaders)
    if set(rates) != set(leaders):
        raise ValueError("owner miss table must cover exactly the 21 checkpoint owners")
    return tuple(sorted(leaders, key=lambda layer: (rates[layer], layer)))


def random_order(topology, seed):
    """Random-control order: followers still before owners, each role shuffled by a frozen seed."""
    import random

    rng = random.Random(f"glm53-random-order-{seed}")
    followers, owners = list(topology.followers), list(topology.leaders)
    rng.shuffle(followers)
    rng.shuffle(owners)
    return tuple(followers + owners)


def validate_tiers(tiers, order, topology):
    tiers = tuple(tiers)
    if (any(type(v) is not int for v in tiers) or not tiers or tiers[0] != 0 or tiers[-1] != LAYERS
            or any(a >= b for a, b in zip(tiers, tiers[1:]))):
        raise ValueError("tiers must start at S0, strictly increase and end at S78")
    if not 8 <= len(tiers) - 1 <= 10:
        raise ValueError("freeze 8 to 10 nonzero pressure tiers")
    if FOLLOWERS not in tiers:
        raise ValueError("S57 must close the follower tiers before any owner tier")
    if set(order[:FOLLOWERS]) != set(topology.followers):
        raise ValueError("layer order must unload all 57 followers before an owner")
    return tiers


def capacity(tiers, *, gpu_kv_bytes, concurrency, device_buffer_size, reserve_blocks,
             context_tokens=None, host_pool_bytes=None):
    """Per-tier GPU demand when every offloaded layer releases all reclaimable pages."""
    blocks = gpu_kv_bytes // MAIN_PAGE_BYTES
    index_blocks = INDEX_BLOCKS_PER_PAGE
    hot = math.ceil(device_buffer_size / PAGE_TOKENS)
    usable = blocks - reserve_blocks
    rows = []
    for tier, offloaded in enumerate(tiers):
        per_page = LAYERS - offloaded + index_blocks
        fixed = offloaded * (hot + RETAINED_TAIL_PAGES)
        pages = (usable // concurrency - fixed) // per_page if usable >= concurrency * fixed else 0
        row = dict(tier=tier, S=offloaded, resident_layers=LAYERS - offloaded,
                   blocks_per_token_page=per_page, hot_and_tail_blocks_per_request=fixed,
                   max_context_tokens=pages * PAGE_TOKENS)
        if context_tokens is not None:
            need = math.ceil(context_tokens / PAGE_TOKENS) * per_page + fixed
            row["requests_at_context"] = usable // need
        rows.append(row)
    result = dict(gpu_blocks=blocks, block_bytes=MAIN_PAGE_BYTES, index_blocks_per_token_page=index_blocks,
                  hot_blocks_per_layer_request=hot, usable_blocks=usable, concurrency=concurrency, tiers=rows)
    if host_pool_bytes is not None:
        host_page = LAYERS * MAIN_PAGE_BYTES
        result.update(host_page_bytes=host_page, host_token_pages=host_pool_bytes // host_page)
    return result


def build(config, *, tiers=DEFAULT_TIERS, owner_miss=None, initial_tier=0, thresholds=None,
          switches=None, geometry=None, planning=None, config_sha256=None, random_seed=None):
    topology = topology_from_config(config)
    rates, source = (None, dict(kind="unmeasured", rule="ascending layer ID")) if owner_miss is None else owner_miss
    order = follower_order(topology) + owner_order(topology, rates)
    followers_rule = FOLLOWER_RULE
    if random_seed is not None:
        if owner_miss is not None:
            raise ValueError("a random-control order ignores owner miss rates")
        order = random_order(topology, random_seed)
        followers_rule = f"seeded-random:{random_seed}"
        source = dict(kind="seeded-random", seed=random_seed)
    tiers = validate_tiers(tiers, order, topology)
    crossing = (planning or {}).get("concurrency", DEFAULT_CONCURRENCY) * (LAYERS + INDEX_BLOCKS_PER_PAGE)
    thresholds = dict(DEFAULT_THRESHOLDS, reserve_blocks=crossing, low_watermark_blocks=2 * crossing) | (
        thresholds or {})
    switches = dict(DEFAULT_SWITCHES, **(switches or {}))
    geometry = dict(DEFAULT_GEOMETRY, **(geometry or {}))
    body = dict(
        schema=SCHEMA, version=1, family="glm53",
        checkpoint=dict(layer_count=LAYERS, config_sha256=config_sha256),
        topology=dict(owners=list(topology.owners), groups=[list(g) for g in topology.groups]),
        layer_order=list(order),
        order=dict(followers=followers_rule, owners=source),
        tiers=list(tiers),
        tier_masks=[sorted(order[:s]) for s in tiers],
        initial_tier=initial_tier, thresholds=thresholds, switches=switches, geometry=geometry,
        formal=source["kind"] == "measured",
    )
    if planning is not None:
        body["planning"] = dict(planning)
        body["capacity"] = capacity(
            tiers, gpu_kv_bytes=planning["gpu_kv_bytes_per_rank"], concurrency=planning["concurrency"],
            device_buffer_size=geometry["device_buffer_size"], reserve_blocks=thresholds["reserve_blocks"],
            context_tokens=planning.get("context_tokens"),
            host_pool_bytes=int(planning["host_pool_gib"] * 2**30) if "host_pool_gib" in planning else None)
    body["digests"] = dict(layer_order=digest(body["layer_order"]), tier_masks=digest(body["tier_masks"]),
                           thresholds=digest(dict(thresholds, initial_tier=initial_tier)))
    validate(body)
    return dict(body, digest=digest(body))


@dataclass(frozen=True)
class Manifest:
    data: dict
    file_sha256: str | None = None

    @property
    def digest(self):
        return self.data["digest"]

    @property
    def layer_order(self):
        return tuple(self.data["layer_order"])

    @property
    def tiers(self):
        return tuple(self.data["tiers"])

    @property
    def topology(self):
        return Topology(tuple(self.data["topology"]["owners"]))

    @property
    def initial_tier(self):
        return self.data["initial_tier"]

    @property
    def thresholds(self):
        return dict(self.data["thresholds"])

    @property
    def switches(self):
        return dict(self.data["switches"])

    @property
    def tp_size(self):
        return self.data["geometry"]["tp_size"]

    def offloaded(self, tier):
        return frozenset(self.layer_order[:self.tiers[tier]])

    def tier_of(self, offload_layers):
        mask = sorted(offload_layers)
        for tier, expected in enumerate(self.data["tier_masks"]):
            if mask == expected:
                return tier
        raise ValueError("layer set is not a frozen tier mask")


def validate(data):
    keys = {"schema", "version", "family", "checkpoint", "topology", "layer_order", "order", "tiers",
            "tier_masks", "initial_tier", "thresholds", "switches", "geometry", "formal", "digests"}
    if (type(data) is not dict or not keys <= set(data) or set(data) - keys - {"planning", "capacity", "digest"}
            or data["schema"] != SCHEMA or data["version"] != 1 or data["family"] != "glm53"):
        raise ValueError("invalid GLM-5.3 dynamic manifest schema")
    topology = Topology(tuple(data["topology"]["owners"]))
    if [list(g) for g in topology.groups] != data["topology"]["groups"]:
        raise ValueError("manifest groups disagree with owners")
    order = data["layer_order"]
    if (type(order) is not list or any(type(v) is not int for v in order)
            or sorted(order) != list(range(LAYERS)) or len(set(order)) != LAYERS):
        raise ValueError("layer_order must list each of the 78 layers once")
    owners, kind = tuple(order[FOLLOWERS:]), data["order"]["owners"]["kind"]
    if kind == "seeded-random":
        seed = data["order"]["owners"]["seed"]
        if (tuple(order) != random_order(topology, seed) or data["formal"]
                or data["order"]["followers"] != f"seeded-random:{seed}"):
            raise ValueError("a random-control order must match its frozen seed")
    elif tuple(order[:FOLLOWERS]) != follower_order(topology) or data["order"]["followers"] != FOLLOWER_RULE:
        raise ValueError("followers must follow the frozen farthest-first order")
    elif kind == "unmeasured":
        if owners != topology.leaders or data["formal"]:
            raise ValueError("an unmeasured owner order is provisional and uses ascending layer IDs")
    elif kind != "measured" or not data["formal"] or set(owners) != set(topology.leaders):
        raise ValueError("owner order source must be measured, unmeasured or seeded-random")
    tiers = validate_tiers(data["tiers"], tuple(order), topology)
    if data["tier_masks"] != [sorted(order[:s]) for s in tiers]:
        raise ValueError("tier masks disagree with the frozen order")
    _strict_int(data["initial_tier"], "initial_tier", high=len(tiers) - 1)
    t = data["thresholds"]
    if set(t) != set(DEFAULT_THRESHOLDS):
        raise ValueError("thresholds must define " + ", ".join(sorted(DEFAULT_THRESHOLDS)))
    _strict_int(t["dwell_steps"], "dwell_steps", low=1)
    _strict_int(t["low_watermark_blocks"], "low_watermark_blocks")
    _strict_int(t["reserve_blocks"], "reserve_blocks")
    _strict_int(t["max_up_tiers"], "max_up_tiers", low=1, high=2)
    s = data["switches"]
    if set(s) != set(DEFAULT_SWITCHES):
        raise ValueError("switches must define " + ", ".join(sorted(DEFAULT_SWITCHES)))
    for key, default in DEFAULT_SWITCHES.items():
        if type(s[key]) is not type(default) or (type(default) is int and s[key] < 0):
            raise ValueError(f"switch {key} must be a {type(default).__name__}")
    if s["active_reclaim_batch_margin_blocks"] and not s["active_reclaim_inflight_native"]:
        raise ValueError("batched reclaim margin applies to the in-flight native reclaim")
    if s["sealed_decode_prewarm_requests"] and (s["sealed_decode_margin_blocks"] or not s["sealed_decode_page_fence"]
                                                or not s["active_reclaim_inflight_native"]):
        raise ValueError("sealed decode prewarm requires in-flight page fencing and no initial free-block target")
    if s["sealed_decode_backup_pages"] and (not s["sealed_decode_page_fence"]
                                            or not s["active_reclaim_inflight_native"]):
        raise ValueError("sealed decode backup requires in-flight page fencing")
    if s["decode_boundary_publication"] and not s["verified_resident_backing"]:
        raise ValueError("decode-boundary publication requires verified resident backing")
    g = data["geometry"]
    if set(g) != set(DEFAULT_GEOMETRY) or g["tp_size"] not in (4, 8) or any(
            g[key] != DEFAULT_GEOMETRY[key] for key in DEFAULT_GEOMETRY
            if key not in ("tp_size", "device_buffer_size")):
        raise ValueError("geometry must be BF16 MLA 64-token pages at TP4 or TP8")
    buffer = g["device_buffer_size"]
    if type(buffer) is not int or buffer < 2048 or buffer % PAGE_TOKENS:
        raise ValueError("device_buffer_size must cover Top-K 2048 in whole pages")
    if "digest" in data:
        body = {key: value for key, value in data.items() if key != "digest"}
        if digest(body) != data["digest"]:
            raise ValueError("manifest digest does not match its content")
    return data


def parse(raw):
    return Manifest(validate(json.loads(raw, object_pairs_hook=_unique)), sha256(raw).hexdigest())


@lru_cache(maxsize=1)
def load_manifest():
    """Read once per process; the launch must pin the exact file bytes."""
    if "VLLM_GLM_LAYER_CONFIG" in os.environ or "VLLM_DYNAMIC_LAYER_CONFIG" in os.environ:
        raise ValueError("GLM dynamic offload excludes the fixed GLM and MiniMax dynamic configurations")
    raw = Path(os.environ[ENV]).read_bytes()
    expected = os.environ.get(SHA_ENV)
    if expected is None or sha256(raw).hexdigest() != expected:
        raise ValueError("GLM dynamic manifest requires its frozen launch SHA256")
    manifest = parse(raw)
    if "digest" not in manifest.data:
        raise ValueError("launch manifests must carry their content digest")
    return manifest


def _plan_steps(manifest, entries):
    tiers = manifest.tiers
    current = manifest.initial_tier
    previous = -1
    steps = []
    for at_step, tier in entries:
        _strict_int(tier, "plan tier", high=len(tiers) - 1)
        _strict_int(at_step, "plan step")
        if tier == current or at_step <= previous:
            raise ValueError("forced steps must change the tier at strictly increasing scheduler steps")
        if tier < current - 1:
            raise ValueError("forced restoration moves down one tier at a time")
        steps.append(dict(at_step=at_step, tier=tier, S=tiers[tier], direction="up" if tier > current else "down"))
        current, previous = tier, at_step
    return steps


def force_plan(manifest, sequence, *, start_step, interval):
    """Controlled transitions for the TP8 closed loop. Each entry is a tier index."""
    if type(interval) is not int or interval < 1:
        raise ValueError("forced transitions need a positive step interval")
    if manifest.switches["hold_tier"]:
        raise ValueError("a held-tier manifest cannot take forced transitions")
    steps = _plan_steps(manifest, [(start_step + i * interval, tier) for i, tier in enumerate(sequence)])
    body = dict(schema=PLAN_SCHEMA, manifest_digest=manifest.digest, steps=steps)
    return dict(body, digest=digest(body))


def parse_plan(raw, manifest):
    if manifest.switches["hold_tier"]:
        raise ValueError("a held-tier manifest cannot take forced transitions")
    plan = json.loads(raw, object_pairs_hook=_unique)
    if (type(plan) is not dict or set(plan) != {"schema", "manifest_digest", "steps", "digest"}
            or plan["schema"] != PLAN_SCHEMA or plan["manifest_digest"] != manifest.digest
            or digest({k: v for k, v in plan.items() if k != "digest"}) != plan["digest"]
            or type(plan["steps"]) is not list):
        raise ValueError("forced plan must match the running manifest")
    if _plan_steps(manifest, [(s.get("at_step"), s.get("tier")) for s in plan["steps"]]) != plan["steps"]:
        raise ValueError("forced plan steps disagree with the manifest tiers")
    return plan


def load_force_plan(manifest):
    path = os.environ.get(PLAN_ENV)
    if not path:
        return None
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != os.environ.get(PLAN_SHA_ENV):
        raise ValueError("forced plan requires its launch SHA256")
    return parse_plan(raw, manifest)


def write_new(path, value):
    with open(path, "x", encoding="ascii") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=1) + "\n")


def emit(stream, record):
    """Append one receipt line under the launch receipt directory, if configured."""
    root = os.environ.get(RECEIPTS_ENV)
    line = json.dumps(record, sort_keys=True, default=list)
    if root:
        with open(Path(root) / f"{stream}.jsonl", "a", encoding="ascii") as out:
            out.write(line + "\n")
    return line


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build", help="freeze a manifest from the checkpoint config")
    b.add_argument("--checkpoint-config", type=Path, required=True)
    b.add_argument("--owner-miss", type=Path, help=f"{MISS_SCHEMA} JSON; omitted means provisional")
    b.add_argument("--tiers", default=",".join(map(str, DEFAULT_TIERS)))
    b.add_argument("--initial-tier", type=int, default=0)
    b.add_argument("--tp", type=int, default=8)
    b.add_argument("--device-buffer-size", type=int, default=4096)
    b.add_argument("--gpu-kv-bytes", type=int, default=22764257280)
    b.add_argument("--host-pool-gib", type=float, default=112)
    b.add_argument("--concurrency", type=int, default=9)
    b.add_argument("--context-tokens", type=int)
    b.add_argument("--random-seed", type=int, help="random-control order with followers before owners")
    b.add_argument("--hold-tier", action="store_true", help="same-layout control: stay at --initial-tier")
    b.add_argument("--out", type=Path, required=True)
    v = commands.add_parser("verify", help="check a manifest and print its digests")
    v.add_argument("manifest", type=Path)
    v.add_argument("--checkpoint-config", type=Path)
    f = commands.add_parser("force-plan", help="write controlled tier transitions")
    f.add_argument("--manifest", type=Path, required=True)
    f.add_argument("--tiers", required=True, help="comma-separated tier indices, e.g. 1,2,1,0")
    f.add_argument("--start-step", type=int, default=64)
    f.add_argument("--interval", type=int, default=64)
    f.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "build":
        raw = args.checkpoint_config.read_bytes()
        planning = dict(gpu_kv_bytes_per_rank=args.gpu_kv_bytes, host_pool_gib=args.host_pool_gib,
                        concurrency=args.concurrency)
        if args.context_tokens is not None:
            planning["context_tokens"] = args.context_tokens
        manifest = build(json.loads(raw), tiers=[int(v) for v in args.tiers.split(",")],
                         owner_miss=load_owner_miss(args.owner_miss) if args.owner_miss else None,
                         initial_tier=args.initial_tier, switches=dict(hold_tier=args.hold_tier),
                         geometry=dict(tp_size=args.tp, device_buffer_size=args.device_buffer_size),
                         planning=planning, config_sha256=sha256(raw).hexdigest(), random_seed=args.random_seed)
        write_new(args.out, manifest)
        result = manifest
    elif args.command == "verify":
        raw = args.manifest.read_bytes()
        result = parse(raw).data
        if args.checkpoint_config is not None:
            config = args.checkpoint_config.read_bytes()
            if (topology_from_config(json.loads(config)).owners != tuple(result["topology"]["owners"])
                    or result["checkpoint"]["config_sha256"] not in (None, sha256(config).hexdigest())):
                raise ValueError("manifest topology differs from the checkpoint")
        print(json.dumps(dict(file_sha256=sha256(raw).hexdigest()), sort_keys=True))
    else:
        manifest = parse(args.manifest.read_bytes())
        result = force_plan(manifest, [int(v) for v in args.tiers.split(",")],
                            start_step=args.start_step, interval=args.interval)
        write_new(args.out, result)
    print(json.dumps({key: result[key] for key in ("digest", "tiers", "formal", "steps") if key in result},
                     sort_keys=True))


if __name__ == "__main__":
    main()
