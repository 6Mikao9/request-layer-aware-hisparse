"""Worker side of GLM dynamic tiers: route publication and host-to-resident restore."""

from dataclasses import dataclass
from functools import wraps
import logging
import re

from runtime import vllm_glm_dynamic_manifest as dm

LOG = logging.getLogger("vllm.hisparse.glm_dynamic.transfer")
RESIDENT_SUFFIX = ".hisparse_resident"
LAYER = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class RestorePage:
    transfer_id: int
    request_id: str
    page_idx: int
    host_block_id: int
    host_page_offset: int
    group_index: int
    destination_block_id: int

    def __post_init__(self):
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a nonempty string")
        for name in ("transfer_id", "page_idx", "host_block_id", "host_page_offset",
                     "group_index", "destination_block_id"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not self.host_block_id or not self.destination_block_id:
            raise ValueError("restore cannot address the reserved null KV block")


def restore_failure_marker(transfer_id):
    """Completion key reported by every rank when the voted restore failed."""
    return -1 - transfer_id


def restore_failure_id(key):
    return -1 - key if type(key) is int and key < 0 else None


def _plan_copies(worker, commands, host_geometry, resident_spec):
    names = worker.cache_layer_names
    by_name = {name: (host, resident) for name, host, resident in
               zip(names, worker.host_caches, worker.resident_caches, strict=True)}
    if len(by_name) != len(names):
        raise ValueError("duplicate native HiSparse layer names")
    groups = worker.kv_cache_config.kv_cache_groups
    rows = worker.kernel_block_size
    seen_ids, destinations, copies = set(), set(), []
    for command in commands:
        if not isinstance(command, RestorePage) or command.transfer_id in seen_ids:
            raise ValueError("restore requires distinct native transfer IDs")
        if command.group_index >= len(groups):
            raise ValueError("restore group is outside the native layout")
        group = groups[command.group_index]
        if not isinstance(group.kv_cache_spec, resident_spec):
            raise ValueError("restore group is not a native resident group")
        layer_names = [name.removesuffix(RESIDENT_SUFFIX) for name in group.layer_names]
        if (not layer_names or any(not name.endswith(RESIDENT_SUFFIX) for name in group.layer_names)
                or any(name not in by_name for name in layer_names)):
            raise ValueError("restore group lacks a native host/resident layer pair")
        if command.host_page_offset >= worker.pages_per_host_block:
            raise ValueError("restore page offset is outside the host block")
        seen_ids.add(command.transfer_id)
        for name in layer_names:
            destination = (name, command.destination_block_id)
            if destination in destinations:
                raise ValueError("restore target aliases another layer page")
            destinations.add(destination)
            host, resident = by_name[name]
            if (resident.ndim != 3 or resident.shape[1] != rows or resident.stride(2) != 1
                    or resident.stride(1) != resident.shape[2] or resident.stride(0) < rows * resident.shape[2]):
                raise ValueError("restore requires contiguous native rows within a resident block")
            row_bytes = resident.shape[2] * resident.element_size()
            block_rows, _ = host_geometry(host, row_bytes)
            if (block_rows != rows * worker.pages_per_host_block or command.host_block_id >= host.shape[0]
                    or command.destination_block_id >= resident.shape[0]):
                raise ValueError("restore page geometry or block index is out of range")
            size = rows * row_bytes
            copies.append((host, command.host_block_id, command.host_page_offset * size,
                           resident, command.destination_block_id, size))
    return copies


def _restore(worker, commands, *, rank, world_size, synchronize, gather, host_geometry,
             resident_spec, copy_page):
    """Vote before and after copying. Every rank returns the same verdict.

    A failed vote leaves the reserved destinations unpublished on every rank, so
    the scheduler can release them and keep the committed tier.
    """
    if world_size not in (4, 8):
        raise ValueError("KV restoration requires a native TP4 or TP8 worker")
    copies, error = [], None
    commands = tuple(commands)
    try:
        copies = _plan_copies(worker, commands, host_geometry, resident_spec)
        synchronize()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    ids = tuple(command.transfer_id for command in commands)
    votes = gather((rank, ids, error))
    if len(votes) != world_size or any(vote[:2] != (index, ids) for index, vote in enumerate(votes)):
        raise RuntimeError(f"KV restore commands differ across TP ranks: {votes}")
    failures = [vote for vote in votes if vote[2] is not None]
    if failures:
        return False, ids, dict(stage="preflight", failures=failures)
    total = 0
    try:
        for copy in copies:
            copy_page(*copy)
            total += copy[-1]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    try:
        synchronize()
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        error = f"{error}, {message}" if error else message
    votes = gather((rank, total, error))
    failures = [vote for vote in votes if vote[2] is not None or vote[1] != total]
    if len(votes) != world_size or failures:
        return False, ids, dict(stage="copy", failures=failures, bytes=total)
    return True, ids, dict(stage="copy", bytes=total, pages=len(commands))


def _copy_tensor_page(host, host_block, offset, resident, resident_block, size):
    import torch

    # Select a block before reinterpreting its bytes. The host tensor can have
    # a padded stride between blocks.
    source = host[host_block].view(torch.uint8)[offset:offset + size]
    target = resident[resident_block].view(torch.uint8).view(-1)
    target.copy_(source, non_blocking=True)


def restore_pages(worker, commands):
    """Restore reserved destinations at a scheduler boundary on every TP rank."""
    import torch
    import torch.distributed as dist
    from vllm.distributed import get_tp_group
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import _host_row_geometry
    from vllm.v1.kv_cache_interface import HiSparseResidentSpec

    tp = get_tp_group()
    device = worker.cache_handles[0].runtime.device

    def gather(vote):
        votes = [None] * tp.world_size
        dist.all_gather_object(votes, vote, group=tp.cpu_group)
        return votes

    ok, ids, detail = _restore(worker, commands, rank=tp.rank_in_group, world_size=tp.world_size,
                               synchronize=lambda: torch.cuda.synchronize(device), gather=gather,
                               host_geometry=_host_row_geometry, resident_spec=HiSparseResidentSpec,
                               copy_page=_copy_tensor_page)
    LOG.info("%s", dm.emit(f"worker-rank-{tp.rank_in_group}", dict(
        event="glm_dynamic_restore", rank=tp.rank_in_group, ok=ok, transfers=len(ids), **detail)))
    return ok, ids


def accept_route(state, command, *, handles, names, vote, set_route, manifest):
    """Validate one scheduler route and reset hot tags of layers that changed.

    ``state`` holds the previous epoch and route. ``vote`` all-gathers a value
    across the TP group; any disagreement stops the worker group.
    """
    if command is None or not hasattr(command, "route_layers"):
        raise ValueError("dynamic worker requires an explicit scheduler route")
    route = tuple(command.route_layers)
    tier = manifest.tier_of(route)
    if getattr(command, "tier", tier) != tier or type(command.epoch) is not int or command.epoch < 0:
        raise ValueError("dynamic worker received a non-frozen tier route")
    prior_route, prior_epoch = state.get("route", ()), state.get("epoch", -1)
    if command.epoch < prior_epoch or command.epoch == prior_epoch and prior_route != route:
        raise ValueError("dynamic worker received a stale or inconsistent route epoch")
    changed = ()
    if command.epoch != prior_epoch:
        expected = (command.epoch, route)
        if any(value != expected for value in vote(expected)):
            raise RuntimeError("dynamic route differs across TP workers")
        # An unseen intermediate move can recycle hot addresses even for a layer
        # offloaded at both ends; aborted proposals also leave epoch gaps.
        changed = (set(prior_route) | set(route) if command.epoch > prior_epoch + 1
                   else set(prior_route) ^ set(route))
        for name, handle in zip(names, handles, strict=True):
            match = LAYER.search(name)
            if match is None:
                raise ValueError("dynamic hot-state reset cannot identify its layer")
            if int(match[1]) in changed:
                handle.runtime.reset_hot_state()
        state.update(route=route, epoch=command.epoch, tier=tier)
    set_route(tier, command.epoch)
    return sorted(changed)


def install_worker(module, manifest):
    from runtime.vllm_glm_dynamic_graph import set_route

    set_route(manifest.initial_tier, 0)
    cls = module.HiSparseConnectorWorker
    original_start, original_updates = cls.start_step, cls.take_transfer_updates
    original_finish = cls.finish_step

    def vote(value):
        import torch.distributed as dist
        from vllm.distributed import get_tp_group
        tp = get_tp_group()
        votes = [None] * tp.world_size
        dist.all_gather_object(votes, value, group=tp.cpu_group)
        return votes

    def accept(self, command):
        state = self.__dict__.setdefault("_glm_dynamic_route", {})
        prior = state.get("epoch")
        changed = accept_route(state, command, handles=self.cache_handles, names=self.cache_layer_names,
                               vote=vote, set_route=set_route, manifest=manifest)
        if state.get("epoch") != prior:
            from vllm.distributed import get_tp_group
            rank = get_tp_group().rank_in_group
            LOG.info("%s", dm.emit(f"worker-rank-{rank}", dict(
                event="glm_dynamic_route", rank=rank, epoch=state["epoch"], tier=state["tier"],
                S=manifest.tiers[state["tier"]], reset_layers=changed,
                previous_epoch_swap=self.__dict__.pop("_glm_dynamic_swap", None))))

    @wraps(original_finish)
    def finish(self, *args, **kwargs):
        delta = original_finish(self, *args, **kwargs)
        if delta is not None:
            # Native statistics are sampled every few steps; totals per route epoch.
            swap = self.__dict__.setdefault("_glm_dynamic_swap", dict(hits=0, misses=0, h2d_bytes=0))
            swap["hits"] += delta.cache_hits
            swap["misses"] += delta.cache_misses
            swap["h2d_bytes"] += delta.host_to_device_bytes
        return delta

    @wraps(original_start)
    def start(self, metadata, *args, **kwargs):
        self.accept_dynamic_route(metadata.command)
        original_start(self, metadata, *args, **kwargs)
        command = metadata.command
        if command.restore_pages:
            ok, ids = restore_pages(self, command.restore_pages)
            done = getattr(self, "_glm_dynamic_restores", [])
            done.extend(ids if ok else [restore_failure_marker(i) for i in ids])
            self._glm_dynamic_restores = done

    @wraps(original_updates)
    def updates(self):
        enqueued, completed = original_updates(self)
        done = getattr(self, "_glm_dynamic_restores", [])
        self._glm_dynamic_restores = []
        # Each rank acknowledges each restore once, success or voted failure.
        return enqueued + [i for i in done if i >= 0], completed + done

    cls.accept_dynamic_route = accept
    cls.start_step, cls.take_transfer_updates, cls.finish_step = start, updates, finish


def install_connector(module):
    """Bind the committed route before an external connector imports KV.

    The native multi-connector binds every child before starting any, but starts
    the external importer before HiSparse; start_step is too late for an import
    that follows a transition.
    """
    cls = module.HiSparseConnector
    original = cls.bind_connector_metadata

    @wraps(original)
    def bind(self, metadata):
        original(self, metadata)
        if self.connector_worker is None:
            raise ValueError("dynamic route binding requires a connector worker")
        self.connector_worker.accept_dynamic_route(metadata.command)

    cls.bind_connector_metadata = bind
