"""Control-plane restoration of native vLLM resident KV pages."""

from dataclasses import dataclass
import logging


LOG = logging.getLogger("vllm.hisparse.dynamic.transfer")
RESIDENT_SUFFIX = ".hisparse_resident"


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


def _plan_copies(worker, commands, host_geometry, resident_spec):
    names = worker.cache_layer_names
    by_name = {name: (host, resident) for name, host, resident in
               zip(names, worker.host_caches, worker.resident_caches, strict=True)}
    if len(by_name) != len(names):
        raise ValueError("duplicate native HiSparse layer names")
    groups = worker.kv_cache_config.kv_cache_groups
    rows = worker.kernel_block_size
    seen_ids = set()
    destinations = set()
    copies = []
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
                    or resident.stride(1) != resident.shape[2]
                    or resident.stride(0) < rows * resident.shape[2]):
                raise ValueError("restore requires contiguous native rows within a resident block")
            row_bytes = resident.shape[2] * resident.element_size()
            block_rows, _ = host_geometry(host, row_bytes)
            if (block_rows != rows * worker.pages_per_host_block
                    or command.host_block_id >= host.shape[0]
                    or command.destination_block_id >= resident.shape[0]):
                raise ValueError("restore page geometry or block index is out of range")
            size = rows * row_bytes
            copies.append((host, command.host_block_id, command.host_page_offset * size,
                           resident, command.destination_block_id, size))
    return copies


def _restore(worker, commands, *, rank, world_size, synchronize, gather, host_geometry,
             resident_spec, copy_page):
    """Validate and drain writes on all ranks before reading shared host pages."""
    if world_size not in (4, 8):
        raise ValueError("KV restoration requires a native TP4 or TP8 worker")
    copies = []
    error = None
    try:
        commands = tuple(commands)
        copies = _plan_copies(worker, commands, host_geometry, resident_spec)
        synchronize()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    votes = gather((rank, commands if error is None else None, error))
    if (len(votes) != world_size
            or any(vote != (index, commands, None) for index, vote in enumerate(votes))):
        raise RuntimeError(f"KV restore preflight failed or commands differ across ranks: {votes}")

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
    if (len(votes) != world_size or any(vote != (index, total, None)
                                       for index, vote in enumerate(votes))):
        raise RuntimeError(f"KV restore copy failed or byte counts differ across ranks: {votes}")
    LOG.info("KV restore completed on TP rank %s, %s bytes, %s pages", rank, total, len(commands))
    return tuple(command.transfer_id for command in commands)


def _copy_tensor_page(host, host_block, offset, resident, resident_block, size):
    import torch

    # Select a block before reinterpreting its bytes. The whole host
    # tensor can have a padded stride between blocks.
    source = host[host_block].view(torch.uint8)[offset:offset + size]
    target = resident[resident_block].view(torch.uint8).view(-1)
    target.copy_(source, non_blocking=True)


def restore_pages(worker, commands):
    """Restore reserved destinations at a safe scheduler boundary on every TP rank.

    The caller keeps host pages live until all ranks complete and publishes
    block tables separately. Failed destinations stay private to the caller.
    """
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

    return _restore(worker, commands, rank=tp.rank_in_group, world_size=tp.world_size,
                    synchronize=lambda: torch.cuda.synchronize(device), gather=gather,
                    host_geometry=_host_row_geometry, resident_spec=HiSparseResidentSpec,
                    copy_page=_copy_tensor_page)
