"""Build private deterministic open-loop metadata from a sealed TP8 P wave."""

from fractions import Fraction
import hashlib
import json
import re


SCHEMA = "minimax-arrival-manifest-v1"
TP = 8
ROW_BYTES = 3 * 60 * 128 * 2  # K, V and index, 60 layers, 128 BF16 elements.
SHA = re.compile(r"[0-9a-f]{64}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _strict_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key in TP8 capsule manifest")
    return value


def _time(value, name):
    if type(value) not in (int, float, str):
        raise ValueError(f"invalid {name}")
    try:
        result = Fraction(str(value))
        representable = 0 <= float(result) < float("inf")
    except (ValueError, OverflowError, ZeroDivisionError):
        raise ValueError(f"invalid {name}") from None
    if not representable or (result and not float(result)):
        raise ValueError(f"invalid {name}")
    return result


def _sources(entries, capsule):
    requests = capsule["requests"]
    sources = []
    seen = set()
    inputs = set()
    for entry in entries:
        rid, selector, prompt_sha = (entry[key] for key in ("rid", "sha", "input_sha"))
        length, first = entry["length"], entry["first"]
        if (type(rid) is not str or not rid or rid in seen
                or type(selector) is not str or not SHA.fullmatch(selector)
                or type(prompt_sha) is not str or not SHA.fullmatch(prompt_sha)
                or type(length) is not int or length <= 4096
                or type(first) is not int or first < 0):
            raise ValueError("invalid or duplicate sealed wave entry")
        request = requests.get(rid)
        if (not isinstance(request, dict) or request.get("selector_manifest") != selector
                or request.get("input_sha") != prompt_sha or type(request.get("first")) is not int
                or request["first"] != first):
            raise ValueError("wave input, selector manifest or P boundary differs from the capsule")
        ranks = request.get("ranks")
        if not isinstance(ranks, list) or len(ranks) != TP:
            raise ValueError("capsule lacks TP8 coverage")
        for chunks in ranks:
            cursor = 0
            for start, count, receipt_sha in chunks:
                if (type(start) is not int or start != cursor or type(count) is not int
                        or count <= 0 or type(receipt_sha) is not str or not SHA.fullmatch(receipt_sha)):
                    raise ValueError("invalid capsule chunk coverage")
                cursor += count
            if cursor != length:
                raise ValueError("capsule prompt length differs from the wave")
        seen.add(rid)
        inputs.add(prompt_sha)
        sources.append(dict(source_rid=rid, input_sha=prompt_sha,
                            selector_manifest_sha256=selector, prompt_tokens=length))
    if len(inputs) < 16 or seen != set(requests):
        raise ValueError("need the full sealed wave with at least 16 distinct source inputs")
    return sources


def build_plan(entries, capsule_raw, *, capsule_sha256, target_rps, warmup_s, measured_s,
               drain_s, run_id, source_bank_size=None, host_bytes_per_rank=0,
               numa_headroom_bytes=None, numa_ranks=TP, max_inflight=None, graph_buckets=()):
    """Return private metadata. The caller supplies a unique run ID and trusted P digest.

    Entries use the sealed steady driver's schema and order. No token IDs are
    emitted. NUMA headroom, when supplied, must be available before staging
    and host pool allocation. The sum is a lower bound excluding overhead.
    """
    if type(run_id) is not str or not RUN_ID.fullmatch(run_id):
        raise ValueError("invalid run_id")
    if _digest(capsule_raw) != capsule_sha256:
        raise ValueError("sealed TP8 capsule SHA256 mismatch")
    capsule = json.loads(capsule_raw, object_pairs_hook=_strict_object)
    if capsule.get("schema") != "minimax-native-tp8-v1":
        raise ValueError("expected a native TP8 capsule")
    sources = _sources(entries, capsule)
    wave_identity = _digest(json.dumps([
        (s["selector_manifest_sha256"], s["input_sha"]) for s in sources
    ]).encode())
    if capsule.get("identity") != wave_identity:
        raise ValueError("sealed TP8 wave identity or source order differs")
    size = len(sources) if source_bank_size is None else source_bank_size
    if type(size) is not int or not 16 <= size <= len(sources):
        raise ValueError("source_bank_size must select at least 16 sealed inputs")
    sources = sources[:size]
    if len({s["input_sha"] for s in sources}) < 16:
        raise ValueError("selected source bank must contain at least 16 distinct inputs")
    source_bank_sha256 = _digest(json.dumps(sources, separators=(",", ":")).encode())
    if type(host_bytes_per_rank) is not int or host_bytes_per_rank < 0:
        raise ValueError("invalid host pool byte estimate")
    if type(numa_ranks) is not int or not 1 <= numa_ranks <= TP:
        raise ValueError("invalid NUMA rank count")
    if max_inflight is not None and (type(max_inflight) is not int or max_inflight <= 0):
        raise ValueError("invalid max_inflight")
    buckets = list(graph_buckets)
    if any(type(b) is not int or b <= 0 for b in buckets) or buckets != sorted(set(buckets)):
        raise ValueError("Graph buckets must be positive, strictly increasing integers")
    bank_bytes = ROW_BYTES * sum(s["prompt_tokens"] for s in sources)
    combined = TP * (bank_bytes + host_bytes_per_rank)
    numa_combined = numa_ranks * (bank_bytes + host_bytes_per_rank)
    if numa_headroom_bytes is not None:
        if type(numa_headroom_bytes) is not int or numa_headroom_bytes < 0:
            raise ValueError("invalid NUMA headroom")
        if numa_combined > numa_headroom_bytes:
            raise ValueError(f"source banks plus host pools need at least {numa_combined} NUMA bytes")

    rate = _time(target_rps, "target_rps")
    warm = _time(warmup_s, "warmup_s")
    measured = _time(measured_s, "measured_s")
    drain = _time(drain_s, "drain_s")
    if not rate or not measured:
        raise ValueError("target_rps and measured_s must be positive")
    if (warm + measured) * rate > 1_000_000:
        raise ValueError("arrival plan exceeds one million materialized arrivals")
    phases = []
    arrivals = []
    source_rids = set(capsule["requests"])
    start = Fraction(0)
    for name, duration in (("warmup", warm), ("measured", measured), ("drain", drain)):
        if not duration:
            continue
        end = start + duration
        if not float(start) < float(end) < float("inf"):
            raise ValueError("phase boundaries cannot be represented in seconds")
        phases.append(dict(name=name, start_s=float(start), end_s=float(end)))
        # One continuously spaced schedule over both offering phases.
        while name != "drain" and (offset := len(arrivals) / rate) < end:
            ordinal = len(arrivals)
            transport = f"arrival-{run_id}-{ordinal:08d}"
            if transport in source_rids:
                raise ValueError("transport RID collides with a sealed source RID")
            time_s = float(offset)
            if not float(start) <= time_s < float(end) or (arrivals and time_s <= arrivals[-1]["at_s"]):
                raise ValueError("arrival timestamps cannot be represented in seconds")
            arrivals.append(dict(transport_rid=transport,
                                 source_rid=sources[ordinal % len(sources)]["source_rid"],
                                 at_s=time_s, phase=name))
        start = end
    if not any(row["phase"] == "measured" for row in arrivals):
        raise ValueError("the planned cadence schedules no arrivals during the measured phase")
    return dict(schema=SCHEMA, tp_size=TP, wave_identity=wave_identity,
                capsule_sha256=capsule_sha256, run_id=run_id, target_rps=float(rate),
                phases=phases, sources=sources, arrivals=arrivals, decode_tokens=512,
                source_bank_sha256=source_bank_sha256,
                declared_limits=dict(max_inflight=max_inflight, graph_buckets=buckets),
                resources=dict(source_bank_bytes_per_rank=bank_bytes,
                               source_bank_bytes_all_ranks=TP * bank_bytes,
                               row_bytes=ROW_BYTES, host_pool_bytes_per_rank=host_bytes_per_rank,
                               combined_lower_bound_bytes=combined,
                               numa_rank_count=numa_ranks,
                               numa_combined_lower_bound_bytes=numa_combined,
                               numa_headroom_bytes=numa_headroom_bytes))
