import json
from pathlib import Path

import pytest

from benchmarks import vllm_hma_batch_producer as p
from benchmarks.vllm_test_geometry_fixtures import minimax_config


@pytest.mark.parametrize(
    "mode,cross,method",
    [
        ("dual-prefix", False, "boundary-prefill"),
        ("native-continuation", False, "boundary-prefill"),
        ("native-continuation", True, "boundary-prefill"),
        ("native-continuation", True, "original-prompt"),
    ],
)
def test_fixed_capture_modes_stop_and_resume(tmp_path, monkeypatch, mode, cross, method):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(minimax_config()))
    (model / "tokenizer.json").write_text("{}")
    workload = tmp_path / "input"
    workload.write_text('{"input_ids":[4,5]}\n{"input_ids":[7,8]}\n')
    entries = p.prepare(tmp_path, workload, model, workload, tp=4)
    (tmp_path / "launch.json").write_text(
        json.dumps(
            dict(
                reference_mode=mode,
                cross_check_first=cross,
                cross_check_method=method,
                output_policy="fixed-512",
                reference_budget=512,
            )
        )
    )
    token = 99
    for e in entries:
        root = Path(e["capture"])
        key = root.name
        (root / "complete.json").write_text(
            json.dumps(
                dict(tp=4, rank_regions=120, first_token=token, input_sha256=key)
            )
        )
        for i in range(4):
            directory = root / f"rank-{i}"
            directory.mkdir()
            (directory / "receipt.json").write_text(
                json.dumps(
                    dict(
                        rank=i,
                        regions={
                            f"{k}-{l}": [] for l in range(60) for k in ("main", "index")
                        },
                        identity=dict(
                            input_ids_sha256=key,
                            tp=4,
                            prompt_tokens=2,
                            first_token=token,
                        ),
                    )
                )
            )
    calls = []

    def complete(url, model, ids, n, policy):
        calls.append((len(ids), n))
        assert policy == "fixed-512"
        if len(ids) == 2:
            (tmp_path / "STOP_AFTER_CURRENT").touch()
            return [token] + list(range(n - 1)), "length"
        return list(range(512)), "length"

    monkeypatch.setattr(p, "complete", complete)
    p.drive(tmp_path, "", "", 512, "fixed-512")
    assert not (tmp_path / "cohort.json").exists()
    assert json.loads((tmp_path / "completed-cohort.json").read_bytes()) == entries[:1]
    assert calls == (
        [(2, 512), (3, 512)]
        if mode == "dual-prefix"
        else [(2, 513)] + ([(2, 513) if method=="original-prompt" else (3, 512)] if cross else [])
    )
    (tmp_path / "STOP_AFTER_CURRENT").unlink()
    p.drive(tmp_path, "", "", 512, "fixed-512")
    assert json.loads((tmp_path / "cohort.json").read_bytes()) == entries
    for e in entries:
        ref = json.loads(Path(e["reference"]).read_bytes())
        assert (
            ref["tokens"] == [99, *range(512)] and len(ref["rank_receipt_sha256"]) == 4
        )


def test_b1_graph_cap_and_original_limit():
    cmd = [
        "--compilation-config",
        '{"cudagraph_capture_sizes":[1,64],"max_cudagraph_capture_size":64,"mode":3}',
        "--max-model-len",
        "64000",
    ]
    p.configure_p(cmd, 35000)
    cfg = json.loads(cmd[cmd.index("--compilation-config") + 1])
    assert (
        cfg["cudagraph_capture_sizes"] == [1]
        and cfg["max_cudagraph_capture_size"] == 1
        and cfg["mode"] == 3
    )
    with pytest.raises(ValueError, match="below real prompt"):
        p.configure_p(["--max-model-len=33000"], 35000)
