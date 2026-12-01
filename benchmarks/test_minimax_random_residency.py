from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from benchmarks.minimax_policy_pair import PRESSURE_ONLY, SOURCE_SHA, encoded, sha, validate_launch
from benchmarks import minimax_policy_pair as policy
from benchmarks.minimax_random_residency import SEEDS, generate
from runtime.elastic_config import parse


def frozen_pair(tmp_path, fixed):
    root = tmp_path / "source"
    root.mkdir()
    validation = root / "wave.json"
    validation.write_bytes(b'{"split":"validation","rids":["secret-wave-marker"]}')
    groups = [[6, 4, 1], [9, 2], [3, 5, 7, 8]]
    order = [i for group in groups for i in group] + [0, *range(10, 60)]
    common = dict(schema="hisparse-elastic-v1", model="minimax_m3", slo=None,
                  layers=dict(eviction_order=groups, pinned_resident=list(range(10, 60)), always_offload=[0]),
                  controller=dict(initial_level=2 if fixed else 0, min_level=2 if fixed else 0,
                                  max_level=2 if fixed else 3, interval_steps=8),
                  features=dict(slo_admission=False), memory=dict(precapture_levels=[2] if fixed else "all"),
                  profile=dict(default_miss_rate=.11))
    hashes = {}
    for arm, mode in (("D", "steady"), ("E", "smooth")):
        cfg = common | dict(mode=mode)
        payload = encoded(cfg)
        (root / f"{arm}.json").write_bytes(payload)
        hashes[arm] = dict(file_sha256=sha(payload), resolved_sha256=parse(cfg).resolve(range(60)).digest)
    manifest = dict(schema="minimax-controlled-pair-v1", training_file_sha256=SOURCE_SHA,
                    order=order, groups=groups, order_sha256=sha(encoded(order)), holdout_result_inputs=[],
                    validation_wave_sha256=sha(validation.read_bytes()), validation_requests=1,
                    fixed_level=2 if fixed else None, admission_experiment="fixed" if fixed else PRESSURE_ONLY,
                    resources=dict(mem_fraction=.94, host_ratio=2, host_budget_gib_per_rank=None), configs=hashes)
    (root / "pair.json").write_bytes(encoded(manifest))
    return root


def generate_controls(source, output):
    return generate(source / "pair.json", source / "D.json", source / "E.json", output)


def test_generated_ingress_ablation_binds_both_arms_and_random_controls(tmp_path):
    wave = tmp_path / "wave.json"
    wave.write_text('{"split":"validation","rids":["example"]}')
    args = SimpleNamespace(heldout_wave=wave, open_swe_scan=None, managed=48, group_size=8,
                           initial_level=None, fixed_level=None, pressure_only=True, slo_ms=None,
                           mem_fraction=.94, host_ratio=2, host_budget_gib_per_rank=None,
                           interval_steps=8, dwell_steps=512, backfill_gbps=6)
    for name, quota in (("legacy", None), ("default", 2), ("ablation", 8)):
        args.out = tmp_path / name
        if quota is not None:
            args.resident_ingress_block_quota = quota
        policy.generate(args)
    for filename in ("pair.json", "D.json", "E.json"):
        assert (tmp_path / "legacy" / filename).read_bytes() == (tmp_path / "default" / filename).read_bytes()
    source = tmp_path / "ablation"
    controls = generate_controls(source, tmp_path / "controls")
    for root in (source, *controls):
        pair = root / "pair.json"
        receipt = json.loads(pair.read_bytes())
        assert receipt["pd_resident_ingress_ablation"] == {"block_quota": 8}
        for arm in ("D", "E"):
            path = root / f"{arm}.json"
            assert parse(json.loads(path.read_bytes())).resident_ingress_block_quota == 8
            validate_launch(pair, arm, path, wave, .94, 2, None)
    pair = source / "pair.json"
    receipt = json.loads(pair.read_bytes())
    receipt["pd_resident_ingress_ablation"]["block_quota"] = 16
    pair.write_bytes(encoded(receipt))
    with pytest.raises(ValueError, match="ingress ablation"):
        validate_launch(pair, "D", source / "D.json", wave, .94, 2, None)
    with pytest.raises(ValueError, match="ingress ablation"):
        generate_controls(source, tmp_path / "rejected")


@pytest.mark.parametrize("fixed", [False, True])
def test_preserves_only_order_and_produces_launchable_pairs(tmp_path, fixed):
    source = frozen_pair(tmp_path, fixed)
    output = tmp_path / "controls"
    paths = generate_controls(source, output)
    assert [path.name for path in paths] == [f"seed-{seed}" for seed in SEEDS]
    orders = []
    for seed, path in zip(SEEDS, paths, strict=True):
        pair_path = path / "pair.json"
        receipt = json.loads(pair_path.read_bytes())
        assert receipt["random_residency"]["seed"] == seed
        assert receipt["random_residency"]["fixed_offloaded_layers"] == (6 if fixed else None)
        assert receipt["random_residency"]["report_all_seeds"] is True
        assert receipt["random_residency"]["holdout_data_read"] is False
        assert "secret-wave-marker" not in pair_path.read_text()
        orders.append(receipt["groups"])
        for arm in "DE":
            candidate_path = path / f"{arm}.json"
            orig = json.loads((source / f"{arm}.json").read_bytes())
            candidate = json.loads(candidate_path.read_bytes())
            restored = deepcopy(candidate)
            restored["layers"]["eviction_order"] = orig["layers"]["eviction_order"]
            assert restored == orig
            a, b = (parse(cfg).resolve(range(60)) for cfg in (orig, candidate))
            assert sorted(a.switchable) == sorted(b.switchable)
            assert [len(group) for group in a.groups] == [len(group) for group in b.groups]
            assert [len(a.offloaded(level)) for level in range(4)] == [len(b.offloaded(level)) for level in range(4)]
            validate_launch(pair_path, arm, candidate_path, source / "wave.json", .94, 2, None)
    assert len({tuple(map(tuple, groups)) for groups in orders}) == len(SEEDS)
    regenerated = generate_controls(source, tmp_path / "repeat")
    for left, right in zip(paths, regenerated, strict=True):
        assert [(left / name).read_bytes() for name in ("D.json", "E.json", "pair.json")] == [
            (right / name).read_bytes() for name in ("D.json", "E.json", "pair.json")]
    with pytest.raises(FileExistsError):
        generate_controls(source, output)


def test_rejects_a_config_with_changed_file_identity(tmp_path):
    source = frozen_pair(tmp_path, True)
    path = source / "D.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match its frozen pair"):
        generate_controls(source, tmp_path / "output")
    assert not (tmp_path / "output").exists()
