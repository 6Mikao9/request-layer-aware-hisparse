"""Pure host-memory admission accounting for MiniMax arrival workers.

All input counters are bytes. The estimates are snapshots, not reservations.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import ctypes
import os
import re


def _bytes(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative byte counter")
    return value


def _get(row, key):
    return _bytes(row[key])


def zone_reserves(zones, *, page_size_bytes):
    """Convert one NUMA node's /proc/zoneinfo managed, protection, low and high pages."""
    page_size = _bytes(page_size_bytes)
    if not zones or page_size == 0:
        raise ValueError("expected populated zones and a positive page size")
    reserve = low = 0
    for zone in zones:
        reserve += min(_get(zone, "managed"), _get(zone, "high") +
                       max(map(_bytes, zone["protection"]), default=0))
        low += _get(zone, "low")
    return dict(reserve_bytes=reserve * page_size, low_watermark_bytes=low * page_size)


def numa_headroom(node, *, reserve_bytes, low_watermark_bytes):
    """Approximate clean local file reclaim without crediting shmem or slab.

    node uses Linux node meminfo names. Obtain the free-page reserve and low
    watermark from this node's zones, expressed using the actual page size.
    """
    reserve = _bytes(reserve_bytes)
    low = _bytes(low_watermark_bytes)
    free = _get(node, "MemFree")
    file_lru = _get(node, "Active(file)") + _get(node, "Inactive(file)")
    dirty = _get(node, "Dirty") + _get(node, "Writeback")
    clean_file = max(0, file_lru - dirty)
    # Shmem is swap-backed and on anon lists. Unevictable is its own list.
    # Neither is credited here, and neither is subtracted again from file LRU.
    file_credit = clean_file - min(clean_file // 2, low)
    return dict(headroom_bytes=max(0, free - reserve + file_credit),
                free_bytes=free, reserve_bytes=reserve, low_watermark_bytes=low,
                file_lru_bytes=file_lru, clean_file_reclaim_estimate_bytes=file_credit)


def cgroup_headroom(cgroups, *, credit_clean_file=False):
    """Return the tightest finite visible memory.max bound across ancestors.

    The default uses uncharged bytes. Optional reclaim is only an estimate
    and is bounded by both LRU and file-type accounting when enabled.
    """
    limits = []
    for row in cgroups:
        limit = row["limit_bytes"]
        if limit is None:
            continue
        current = _get(row, "current_bytes")
        credit = 0
        if credit_clean_file:
            stat = row["stat"]
            disk = max(0, _get(stat, "file") - _get(stat, "shmem"))
            file_lru = _get(stat, "active_file") + _get(stat, "inactive_file")
            dirty = _get(stat, "file_dirty") + _get(stat, "file_writeback")
            credit = max(0, min(disk, file_lru) - dirty)
        limits.append(max(0, _bytes(limit) - current + credit))
    return min(limits, default=None)


@dataclass(frozen=True)
class RankHostPeak:
    """Additional retained bytes and the transient bytes in each phase."""

    numa_node: int
    bank_bytes: int
    host_pool_bytes: int
    stage_scratch_bytes: int
    bootstrap_extra_bytes: int
    steady_extra_bytes: int

    def demands(self):
        retained = _bytes(self.bank_bytes) + _bytes(self.host_pool_bytes)
        return {
            "bootstrap": retained + _bytes(self.stage_scratch_bytes) + _bytes(self.bootstrap_extra_bytes),
            "steady": retained + _bytes(self.steady_extra_bytes),
        }


def evaluate_headroom(ranks, *, global_available_bytes, node_headroom_bytes: Mapping,
                      cgroup_headroom_bytes=None):
    """Check both phases against global, NUMA-local, and cgroup headroom.

    Count allocations absent from the baseline snapshot. Measured residual
    charges already in memory.current or MemAvailable are represented there.
    """
    if not ranks:
        raise ValueError("expected at least one rank")
    global_available = _bytes(global_available_bytes)
    cgroup = None if cgroup_headroom_bytes is None else _bytes(cgroup_headroom_bytes)
    phase_demands = {"bootstrap": {}, "steady": {}}
    for rank in ranks:
        node = _bytes(rank.numa_node)
        for phase, needed in rank.demands().items():
            scoped = phase_demands[phase]
            scoped[node] = scoped.get(node, 0) + needed
    phases = {}
    for phase, needed in phase_demands.items():
        total = sum(needed.values())
        headroom = {node: _bytes(node_headroom_bytes[node]) for node in needed}
        phases[phase] = dict(
            total_bytes=total, need_by_node=needed, node_headroom_bytes=headroom,
            fits_global=total <= global_available,
            fits_cgroup=cgroup is None or total <= cgroup,
            fits_all_nodes=all(value <= headroom[node] for node, value in needed.items()),
        )
    return dict(global_available_bytes=global_available, cgroup_headroom_bytes=cgroup,
                phases=phases, fits=all(row["fits_global"] and row["fits_cgroup"] and row["fits_all_nodes"]
                                        for row in phases.values()))


def _meminfo_bytes(text, *, node=False):
    results = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if node:
            key = key.split(maxsplit=2)[-1]
        fields = value.split()
        if len(fields) == 2 and fields[1] == "kB":
            results[key] = int(fields[0]) * 1024
    return results


def _zoneinfo(text):
    nodes = {}
    zone = None
    for line in text.splitlines():
        if match := re.match(r"Node\s+(\d+), zone\s+(\S+)", line):
            zone = {}
            nodes.setdefault(int(match[1]), []).append(zone)
        elif zone is not None:
            if match := re.fullmatch(r"\s*(managed|low|high)\s+(\d+)\s*", line):
                zone[match[1]] = int(match[2])
            elif match := re.fullmatch(r"\s*protection:\s*\(([^()]+)\)\s*", line):
                zone["protection"] = [int(part) for part in match[1].split(",")]
    return nodes


def _node_set(spec):
    nodes = set()
    for token in spec.split(","):
        ends = [int(i) for i in token.split("-")]
        nodes.update(range(ends[0], ends[-1] + 1))
    return nodes


def memory_binding():
    """Return current Linux policy mode and nodemask via libnuma."""
    library = ctypes.CDLL("libnuma.so.1")
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    size = library.numa_num_possible_nodes()
    if size <= 0:
        raise RuntimeError("invalid Linux possible NUMA node count")
    maxnode = size + 1
    words = (ctypes.c_ulong * ((maxnode + bits - 1) // bits))()
    mode = ctypes.c_int()
    get_policy = library.get_mempolicy
    get_policy.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_ulong),
                           ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong)
    if get_policy(ctypes.byref(mode), words, maxnode, None, 0):
        raise RuntimeError("cannot read Linux memory policy")
    return mode.value, {node for node in range(size) if words[node // bits] & (1 << (node % bits))}


def _gpu_numa_node(gpu_id, pci_root):
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    address = ctypes.create_string_buffer(32)
    if (driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), gpu_id)
            or driver.cuDeviceGetPCIBusId(address, len(address), device)):
        raise RuntimeError("cannot identify CUDA device PCI locality")
    domain, bus, slot = address.value.decode().lower().split(":")
    return int((pci_root / f"{int(domain, 16):04x}:{bus}:{slot}" / "numa_node").read_text())


def staging_snapshot(*, gpu_id, proc=Path("/proc"), node_root=Path("/sys/devices/system/node"),
                     cgroup_mount=Path("/sys/fs/cgroup"), read_binding=memory_binding,
                     pci_root=Path("/sys/bus/pci/devices"), gpu_node=_gpu_numa_node, page_size=None):
    """Read one process's memory state and the NUMA node that can serve staging."""
    from benchmarks.minimax_pd_steady import host_snapshot

    status = dict(line.split(":", 1) for line in (proc / "self/status").read_text().splitlines()
                  if ":" in line)
    allowed = _node_set(status["Mems_allowed_list"].strip())
    mode, bound = read_binding()
    locality = "linux_mpol_bind"
    if mode == 2:  # MPOL_BIND
        placement = allowed & bound
    elif mode in (0, 1, 4):  # MPOL_DEFAULT, MPOL_PREFERRED, MPOL_LOCAL
        cpus = _node_set(status["Cpus_allowed_list"].strip())
        placement = {node for node in allowed if cpus <= _node_set(
            (node_root / f"node{node}" / "cpulist").read_text().strip())}
        placement &= {gpu_node(gpu_id, pci_root)}
        if mode == 1 and bound:
            placement &= bound
        locality = "cpu_affinity_and_gpu_first_touch"
    else:
        raise ValueError("unsupported NUMA allocation policy for arrival staging")
    if len(placement) != 1:
        raise ValueError("arrival staging requires one verifiable NUMA memory node per rank")
    node, = placement
    info = _meminfo_bytes((node_root / f"node{node}" / "meminfo").read_text(), node=True)
    zones = _zoneinfo((proc / "zoneinfo").read_text())[node]
    reserve = zone_reserves(zones, page_size_bytes=page_size or os.sysconf("SC_PAGE_SIZE"))
    mapped = {}
    with (proc / "self/numa_maps").open() as handle:
        for line in handle:
            counts = re.findall(r"\bN(\d+)=(\d+)\b", line)
            if counts:
                match = re.search(r"\bkernelpagesize_kB=(\d+)\b", line)
                if not match:
                    raise ValueError("Linux numa_maps lacks its mapping page size")
                for target, pages in counts:
                    key = int(target)
                    mapped[key] = mapped.get(key, 0) + int(pages) * int(match[1]) * 1024
    return dict(pid=os.getpid(), numa_node=node, mems_allowed=sorted(allowed),
                memory_policy=mode, memory_policy_nodes=sorted(bound), verified_locality=locality,
                process_status={key: status[key].strip() for key in (
                    "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmLck", "VmPin", "Cpus_allowed_list")
                                if key in status},
                process_mapped_numa_bytes=mapped,
                node_meminfo_bytes=info, node_budget=numa_headroom(info, **reserve),
                host=host_snapshot(proc=proc, cgroup_mount=cgroup_mount))
