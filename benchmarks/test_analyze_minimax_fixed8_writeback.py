from hashlib import sha256
import json
import shutil

import pytest

from benchmarks import analyze_minimax_fixed8_writeback as writeback
from benchmarks.test_analyze_minimax_fixed8_calibration import block, write
from runtime.elastic_config import parse


@pytest.fixture
def ablation(block):
    base = block / "policies/T8"
    candidate = block / "writeback-policy"
    candidate.mkdir()
    old_pair = (base / "pair.json").read_bytes()
    pair = json.loads(old_pair)
    pair["engineering_ablation"] = dict(source_pair_sha256=sha256(old_pair).hexdigest(),
                                       scope=writeback.SCOPE, changes={arm: {
                                           "only_changed_features": list(writeback.FLAGS)
                                       } for arm in ("D", "E")})
    for arm in ("D", "E"):
        config = json.loads((base / f"{arm}.json").read_bytes())
        config.setdefault("features", {}).update({key: True for key in writeback.FLAGS})
        path = candidate / f"{arm}.json"
        write(path, config)
        pair["configs"][arm] = dict(file_sha256=sha256(path.read_bytes()).hexdigest(),
                                    resolved_sha256=parse(config).resolve(range(60)).digest)
    pair_path = candidate / "pair.json"
    write(pair_path, pair)
    run = block / "T8-WB"
    shutil.copytree(block / "T8", run)
    pair_sha = sha256(pair_path.read_bytes()).hexdigest()
    for name in ("complete.json", "plan.json"):
        path = run / name
        value = json.loads(path.read_bytes())
        value["config_pair_sha256"] = pair_sha
        write(path, value)
    return block / "T8", run, base, candidate


def test_reports_same_wave_combined_switch_and_redacts_private_outputs(ablation):
    report = writeback.analyze(*ablation)
    assert report["ordinals"] == [33, 288]
    assert report["slowest_rank_step"]["cuda"] == dict(
        t8_step_ms=36, t8_wb_step_ms=36, t8_wb_minus_t8_ms=0, t8_wb_over_t8=1, fractional_change=0)
    assert report["cross_arm_suffix_comparison"]["exact_decode_suffix_matches"] == 32
    assert report["actual_equal_pool_capacity"]["end"]["device_main_and_index_bytes"] == [
        writeback.TARGET_BYTES] * 8
    assert report["writeback_features_enabled_together"] == list(writeback.FLAGS)
    assert "private-0" not in json.dumps(report)


def test_rejects_even_a_rehashed_unrelated_e_change(ablation):
    candidate = ablation[-1]
    path = candidate / "E.json"
    config = json.loads(path.read_bytes())
    config["controller"]["interval_steps"] += 1
    write(path, config)
    pair_path = candidate / "pair.json"
    pair = json.loads(pair_path.read_bytes())
    pair["configs"]["E"].update(file_sha256=sha256(path.read_bytes()).hexdigest(),
                                resolved_sha256=parse(config).resolve(range(60)).digest)
    write(pair_path, pair)
    with pytest.raises(ValueError, match="E config is not"):
        writeback.analyze(*ablation)


def test_rejects_wrong_ablation_source_pair(ablation):
    path = ablation[-1] / "pair.json"
    pair = json.loads(path.read_bytes())
    pair["engineering_ablation"]["source_pair_sha256"] = "0" * 64
    write(path, pair)
    with pytest.raises(ValueError, match="original T8 pair"):
        writeback.analyze(*ablation)
