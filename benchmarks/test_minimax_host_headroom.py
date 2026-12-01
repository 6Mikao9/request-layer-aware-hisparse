from benchmarks.minimax_host_headroom import (
    RankHostPeak,
    cgroup_headroom,
    evaluate_headroom,
    numa_headroom,
    staging_snapshot,
    zone_reserves,
)


def test_node_file_lru_excludes_shmem_and_unevictable_without_double_subtraction():
    node = {"MemFree": 100, "Active(file)": 20, "Inactive(file)": 10, "Dirty": 4,
            "Writeback": 1, "FilePages": 1000, "Shmem": 960, "Mlocked": 70, "Unevictable": 80}
    result = numa_headroom(node, reserve_bytes=10, low_watermark_bytes=6)
    assert result["clean_file_reclaim_estimate_bytes"] == 19
    assert result["headroom_bytes"] == 109


def test_zone_reserve_in_pages_caps_protection_and_high_at_managed():
    zones = [dict(managed=30, high=15, low=8, protection=[0, 20]),
             dict(managed=90, high=6, low=4, protection=[0, 2])]
    assert zone_reserves(zones, page_size_bytes=4096) == {
        "reserve_bytes": 38 * 4096, "low_watermark_bytes": 12 * 4096}


def test_tightest_cgroup_ancestor_and_opt_in_reclaim_without_shmem():
    row = dict(limit_bytes=500, current_bytes=470,
               stat=dict(file=100, shmem=95, active_file=20, inactive_file=10,
                         file_dirty=1, file_writeback=1))
    assert cgroup_headroom([dict(limit_bytes=None), row]) == 30
    assert cgroup_headroom([row], credit_clean_file=True) == 33
    assert cgroup_headroom([]) is None
    assert cgroup_headroom([row, dict(limit_bytes=1_000, current_bytes=971)]) == 29


def test_bootstrap_can_fail_numa_while_global_and_steady_fit():
    ranks = [RankHostPeak(0, 20, 43, 2, 4, 1)] * 4 + [RankHostPeak(1, 20, 43, 2, 4, 1)] * 4
    result = evaluate_headroom(ranks, global_available_bytes=639,
                               node_headroom_bytes={0: 270, 1: 360}, cgroup_headroom_bytes=600)
    assert not result["fits"]
    assert result["phases"]["bootstrap"]["need_by_node"] == {0: 276, 1: 276}
    assert not result["phases"]["bootstrap"]["fits_all_nodes"]
    assert result["phases"]["bootstrap"]["fits_global"]
    assert result["phases"]["steady"]["fits_all_nodes"]


def test_snapshot_resolves_default_policy_using_cpu_affinity_and_gpu_node(tmp_path):
    proc, nodes = tmp_path / "proc", tmp_path / "node"
    (proc / "self").mkdir(parents=True)
    (proc / "self/status").write_text(
        "VmRSS:\t64 kB\nMems_allowed_list:\t0-1\nCpus_allowed_list:\t4-5\n")
    (proc / "self/cgroup").write_text("0::/\n")
    (proc / "self/numa_maps").write_text("start default anon=3 N0=1 N1=2 kernelpagesize_kB=4\n")
    (proc / "meminfo").write_text("MemTotal: 2000 kB\nMemAvailable: 1000 kB\n")
    (proc / "zoneinfo").write_text(
        "Node 1, zone Normal\n low 1\n high 2\n managed 1000\n protection: (0, 1)\n")
    for node, cpus in enumerate(("0-3", "4-7")):
        (nodes / f"node{node}").mkdir(parents=True)
        (nodes / f"node{node}" / "cpulist").write_text(cpus)
    (nodes / "node1/meminfo").write_text(
        "Node 1 MemFree: 400 kB\nNode 1 Active(file): 30 kB\nNode 1 Inactive(file): 20 kB\n"
        "Node 1 Dirty: 1 kB\nNode 1 Writeback: 2 kB\n")
    report = staging_snapshot(gpu_id=3, proc=proc, node_root=nodes,
                              cgroup_mount=tmp_path / "cgroup", page_size=4096,
                              read_binding=lambda: (0, set()), gpu_node=lambda gpu, root: 1)
    assert report["numa_node"] == 1
    assert report["verified_locality"] == "cpu_affinity_and_gpu_first_touch"
    assert report["process_mapped_numa_bytes"] == {0: 4096, 1: 8192}
    assert report["node_budget"]["headroom_bytes"] == 431 * 1024
