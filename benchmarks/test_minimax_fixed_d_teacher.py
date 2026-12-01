import json

import pytest

from benchmarks import minimax_fixed_d_teacher as fixed
from benchmarks.test_analyze_minimax_fixed8_calibration import block
from benchmarks.test_analyze_minimax_fixed8_writeback import ablation


def test_random_t8_requires_the_predeclared_seed_and_exact_source_pair(block):
    t8 = block / "policies/T8"
    r8 = block / f"random/seed-{fixed.SEED}"
    policies, changes = fixed.fixed_policies(t8, r8, "t8-r8")
    assert changes == {}
    assert len(policies[0][2].offloaded(1)) == len(policies[1][2].offloaded(1)) == 8
    assert policies[0][2].offloaded(1) != policies[1][2].offloaded(1)
    with pytest.raises(ValueError, match="matching T8 random control"):
        fixed.fixed_policies(t8, block / f"random/seed-{fixed.SEED + 1}", "t8-r8")
    pair_path = r8 / "pair.json"
    receipt = json.loads(pair_path.read_bytes())
    receipt["random_residency"]["source_pair_sha256"] = "0" * 64
    pair_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="matching T8 random control"):
        fixed.fixed_policies(t8, r8, "t8-r8")


def test_fixed_policy_identity_and_exact_writeback_switches(block, ablation):
    policies, changes = fixed.fixed_policies(block / "policies/T0", block / "policies/T8", "t0-t8")
    assert not changes and not policies[0][2].offloaded(0) and len(policies[1][2].offloaded(1)) == 8
    with pytest.raises(ValueError, match="declared level change"):
        fixed.fixed_policies(block / "policies/T0", next((block / "random").iterdir()), "t0-t8")
    _, _, old, new = ablation
    policies, changes = fixed.fixed_policies(old, new, "t8-wb")
    assert changes == {key: [False, True] for key in fixed.FLAGS}
    assert policies[0][2].offloaded(1) == policies[1][2].offloaded(1)
    with pytest.raises((KeyError, ValueError)):
        fixed.fixed_policies(old, old, "t8-wb")


def test_requires_config_receipt_from_every_rank(block, tmp_path):
    policy, _ = fixed.fixed_policies(block / "policies/T0", block / "policies/T8", "t0-t8")
    _, _, config, _, file_sha = policy[0]
    log = tmp_path / "worker.log"
    fields = dict(event="hisparse_elastic_bound", tp_size=8, config_file_sha256=file_sha,
                  config_sha256=config.digest, resolved_config=config.as_dict(),
                  physical_chunks=1024, chunk_bytes=2 << 20,
                  physical_pool_scope="main_and_index", index_stock_bytes=10)
    lines = [json.dumps(fields | {"rank": rank}) for rank in range(8)]
    log.write_text("\n".join(lines))
    assert len(fixed.bound_ranks(log, config, file_sha)) == 8
    log.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="missing fixed D worker"):
        fixed.bound_ranks(log, config, file_sha)
    log.write_text("\n".join([*lines[:-1], json.dumps(fields | {"rank": 7, "config_sha256": "bad"})]))
    with pytest.raises(ValueError, match="invalid fixed D worker"):
        fixed.bound_ranks(log, config, file_sha)
