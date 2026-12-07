from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from benchmarks import minimax_fixed_calibration as calibration
from benchmarks import minimax_policy_pair as policy
from benchmarks import minimax_random_residency as random_controls
from runtime.elastic_config import parse


def source_pair(tmp_path, *, group_size=8):
    wave = tmp_path / "wave.json"
    wave.write_text('{"split":"validation","rids":["example"]}')
    root = tmp_path / "auto"
    policy.generate(SimpleNamespace(
        heldout_wave=wave, out=root, open_swe_scan=None, managed=48, group_size=group_size,
        initial_level=None, fixed_level=None, pressure_only=True, slo_ms=None, mem_fraction=.94,
        host_ratio=4, host_budget_gib_per_rank=None, interval_steps=8, dwell_steps=512,
        backfill_gbps=6.0, baseline_index_vmm=True, resident_ingress_block_quota=8))
    return root, wave


def test_fixed_configs_preserve_source_and_random_t8_is_launchable(tmp_path):
    root, wave = source_pair(tmp_path)
    out = tmp_path / "calibration"
    inputs = {path: path.read_bytes() for path in root.iterdir()}
    calibration.main(["--pair", str(root / "pair.json"), "--wave", str(wave), "--out", str(out)])
    for level, directory in enumerate((out / "T0", out / "T8")):
        receipt = json.loads((directory / "pair.json").read_bytes())
        assert receipt["fixed_level"] == level
        assert receipt["fixed_calibration"] == {
            "source_pair_sha256": policy.sha(inputs[root / "pair.json"]), "offloaded_layers": level * 8}
        for arm in ("D", "E"):
            filename = f"{arm}.json"
            path = directory / filename
            config = json.loads(path.read_bytes())
            expected = deepcopy(json.loads(inputs[root / filename]))
            expected["controller"].update(initial_level=level, min_level=level, max_level=level)
            expected["memory"]["precapture_levels"] = [level]
            assert config == expected
            cfg = parse(config).resolve(range(60))
            assert len(cfg.offloaded(level)) == 8 * level
            assert receipt["initial_resident_layers"] == sorted(set(range(60)) - cfg.offloaded(level))
            assert policy.validate_launch(directory / "pair.json", arm, path, wave, .94, 4, None)
    assert all(path.read_bytes() == data for path, data in inputs.items())
    t8 = out / "T8"
    generated = random_controls.generate(t8 / "pair.json", t8 / "D.json", t8 / "E.json", tmp_path / "random")
    assert len(generated) == 3
    for control in generated:
        assert policy.validate_launch(control / "pair.json", "D", control / "D.json", wave, .94, 4, None)
        assert parse(json.loads((control / "D.json").read_bytes())).resident_ingress_block_quota == 8
    with pytest.raises(FileExistsError):
        calibration.derive(root / "pair.json", root / "D.json", root / "E.json", wave, out)


@pytest.mark.parametrize("failure", ["group", "wave", "config"])
def test_rejects_invalid_source_before_creating_output(tmp_path, failure):
    root, wave = source_pair(tmp_path, group_size=12 if failure == "group" else 8)
    out = tmp_path / "calibration"
    expected = "eight-layer"
    if failure == "wave":
        wave.write_text('{"split":"validation","rids":["wrong"]}')
        expected = "validation wave"
    if failure == "config":
        with (root / "D.json").open("ab") as handle:
            handle.write(b" ")
        expected = "frozen pair receipt"
    with pytest.raises(ValueError, match=expected):
        calibration.derive(root / "pair.json", root / "D.json", root / "E.json", wave, out)
    assert not out.exists()
