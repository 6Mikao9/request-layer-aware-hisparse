"""One TP8 MiniMax eight-request full graph qualification from existing TP4 SSD capture."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

if __package__:
    from .virtual_pd_minimax import REPO
else:
    from virtual_pd_minimax import REPO

GRAPH_BUNDLE_SHA = "5ee673a7b9759a758570aadc44dca9de98484c62373f21e28d28fc899e44df4c"


ORIGINAL_COLD_CHECK = '        need(q.kv.kv_committed_len==e["length"] and q.output_ids==[e["first"]]\n             and e["length"]>4096 and c._skip_first_backup[row]\n             and bool((c.req_device_buffer_tokens[:,row,:4096]==-1).all()),"unexpected long direct-admit state")'
COLD_HELPER = """def check_cold(s,c,q,e,row):
    def check(ok,reason):
        if not ok:
            rank=s.disagg_decode_transfer_queue.tp_rank
            path=Path(os.environ["MM_WAVE_EVENTS"])/f"rejected-cold-rank-{rank}.json"
            with path.open("x") as f:
                json.dump(dict(rank=rank,reason=reason,output_container=type(q.output_ids).__name__,
                               output_count=len(q.output_ids),token_map_shape=list(c.req_device_buffer_tokens.shape)),f)
            raise RuntimeError("long direct admit: "+reason)
    check(q.kv.kv_committed_len==e["length"],"committed_length")
    check(len(q.output_ids)==1,"boundary_token_count")
    check(q.output_ids[0]==e["first"],"boundary_token_value")
    check(e["length"]>4096 and c.device_buffer_size==4096,"long_request_H4096")
    tokens=c.req_device_buffer_tokens
    check(tokens.ndim==3 and tokens.shape[0]==60 and 0<=row<tokens.shape[1] and tokens.shape[2]>=4096,"token_map_geometry")
    check(c._skip_first_backup[row],"skip_first_backup")
    check(bool((tokens[:,row,:4096]==-1).all()),"historical_slots_cold")

"""
FIXED_WAVE_SHA = "783fc8a839df010e8d5d53d358a3fc8f0b0fea6426180eba24bab0c845f74353"


def repair_wave(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "add7cd409b1506c9924ee0f00253df55eca9b604c0f8373e3bfde623a773ede1":
        raise ValueError("unknown B8 wave admission source")
    patched = source.decode().replace(ORIGINAL_COLD_CHECK, "        check_cold(s,c,q,e,row)").replace(
        "def release(s,items):", COLD_HELPER + "def release(s,items):").encode()
    if hashlib.sha256(patched).hexdigest() != FIXED_WAVE_SHA:
        raise ValueError("B8 wave repair digest mismatch")
    path.write_bytes(patched)


def configure(base, config, devices):
    stock_command = base.command
    stock_environment = base.environment

    def command(options, arm):
        upstream = stock_command(options, arm)
        upstream = upstream[upstream.index("--model-path"):]
        return [sys.executable, "-u", "-m", "runtime.launch", "--hisparse-elastic-config",
                str(config), "--sm80-bf16-projections", "--", *upstream]

    def environment(*args):
        env = stock_environment(*args)
        env.update(CUDA_VISIBLE_DEVICES=devices, HISPARSE_MINIMAX_FILE_HANDOFF="b8")
        env["PYTHONPATH"] = str(REPO) + os.pathsep + env["PYTHONPATH"]
        return env

    base.command = command
    base.environment = environment


def enable_overlap(runner):
    from benchmarks.minimax_overlap import verify
    stock_patch = runner.patch_overlay
    stock_command = runner.base.command
    stock_env = runner.base.environment

    def patch_overlay(overlay):
        stock_patch(overlay)
        path = overlay / "sglang/srt/disaggregation/import_wave.py"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != FIXED_WAVE_SHA:
            raise ValueError("unrecognized MiniMax wave source")
        text = raw.decode().replace("from .import_replay import install_for_import",
                                    "from benchmarks.minimax_overlap import install_observer").replace(
            "install_for_import([q.rid for q in cohort]", "install_observer(s,[q.rid for q in cohort]")
        path.write_bytes(text.encode())

    def command(options, arm):
        cmd = stock_command(options, arm)
        if arm != "import" or cmd.count("--disable-overlap-schedule") != 1:
            raise ValueError("expected pinned non-overlap import argv")
        cmd.remove("--disable-overlap-schedule")
        return cmd

    def environment(*args):
        env = stock_env(*args)
        env["HISPARSE_MINIMAX_FILE_HANDOFF"] = "b8-overlap"
        env["PYTHONPATH"] = str(REPO) + os.pathsep + env["PYTHONPATH"]
        return env

    runner.patch_overlay, runner.verify = patch_overlay, verify
    runner.base.command, runner.base.environment = command, environment


def enable_resident(runner):
    patch = runner.patch_overlay
    command = runner.base.command
    verify = runner.verify
    save = runner.base.save

    def resident_overlay(overlay):
        patch(overlay)
        d = overlay / "sglang/srt/disaggregation"
        file = d / "file_handoff.py"
        if hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != "14f72e2919b575ec24e944883a044782b735a26dc58bc16087811355f6275749":
            raise ValueError("unexpected B8 transport")
        text = file.read_bytes().decode()
        text = text[:text.index("def commit(queue,dreq):")] + "from benchmarks.minimax_resident import commit\n"
        file.write_bytes(text.encode())
        file = d / "import_wave.py"
        if hashlib.sha256(file.read_bytes()).hexdigest() != "620f532d83a967296e347f12b81959c7112a30043f1758d6d1ac0495f799af32":
            raise ValueError("unexpected B8 overlap wave")
        text = file.read_bytes().decode()
        start,end = text.index("def check_cold("),text.index("def release(s,items):")
        text = text[:start] + text[end:]
        text = text.replace("check_cold(s,c,q,e,row)",
            'need(c is None and not s.enable_hisparse and list(q.output_ids)==[e["first"]] and q.kv.kv_committed_len==e["length"],"resident admission mismatch")')
        text = text.replace("cold=True","resident=True")
        file.write_bytes(text.encode())

    def resident_command(options, arm):
        cmd = command(options,arm)
        argv = cmd[cmd.index("--model-path"):]
        argv.remove("--enable-hisparse")
        i = argv.index("--hisparse-config")
        del argv[i:i+2]
        return [sys.executable,"-u","-m","benchmarks.minimax_resident",*argv]

    def verify_resident(events,entries):
        result = verify(events,entries)
        for rank in range(8):
            rows = [json.loads(line) for line in (events/f"wave-rank-{rank}.jsonl").read_bytes().splitlines()]
            ready = [r for r in rows if r["event"]=="ready"]
            if (len(ready)!=len(entries) or not all(r.get("resident") is True for r in ready)
                    or {r["rid"] for r in ready}!={e["rid"] for e in entries}):
                raise ValueError("missing native resident admission evidence")
        return dict(result,initial_state="resident",enable_hisparse=False)

    def resident_save(path,data):
        if path.name=="plan.json":
            data=dict(data,import_initial_state="resident",enable_hisparse=False)
        return save(path,data)

    runner.patch_overlay, runner.base.command = resident_overlay,resident_command
    runner.verify,runner.base.save = verify_resident,resident_save


def select_wave(original, selected):
    def manifests(root, n):
        ledger = (root / "completed.jsonl").read_bytes().splitlines()
        all_paths = original(root, len(ledger))
        by_id = {path.parent.name: path for path in all_paths}
        if len(selected) != n or len(set(selected)) != n or set(selected) - by_id.keys():
            raise ValueError("select eight distinct request IDs from the producer ledger")
        return [by_id[rid] for rid in selected]
    return manifests


def compare_reference(out, reference):
    def tokens(directory):
        wave = json.loads((directory / "wave.json").read_bytes())
        results = json.loads((directory / "private-response.json").read_bytes())
        if len(wave) != 8 or len(results) != 8:
            raise ValueError("incomplete B8 response")
        values = {}
        for entry, result in zip(wave, results):
            meta = result["meta_info"]
            ids = [item[1] for item in meta["output_token_logprobs"]]
            if meta["id"] != entry["rid"] or len(ids) != 8 or ids[0] != entry["first"]:
                raise ValueError("wrong request or boundary token in response")
            values[entry["sha"]] = ids
        if len(values) != 8:
            raise ValueError("duplicate response identity")
        return values

    plan = json.loads((reference / "plan.json").read_bytes())
    proof = json.loads((reference / "complete.json").read_bytes())
    if (not {"elastic_kv.launch", "benchmarks.minimax_resident"}.intersection(plan["cmd"])
            or proof["actual_graph_replay"]["returned_replays"] not in (56, 64)):
        raise ValueError("reference must be a completed stock graph wave")
    if tokens(out) != tokens(reference):
        raise ValueError("stock and candidate greedy output IDs differ")
    (out / "stock-comparison.json").write_text(json.dumps({"requests": 8, "matching_token_ids": 64}))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "capture", "sealed", "model", "sglang-python", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    arm = p.add_mutually_exclusive_group(required=True)
    arm.add_argument("--elastic-config", type=Path)
    arm.add_argument("--stock", action="store_true")
    arm.add_argument("--resident", action="store_true", help="native device main KV and index KV; requires --overlap")
    p.add_argument("--reference", type=Path, help="compare every generated ID with a completed stock B8 directory")
    p.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    wave = p.add_mutually_exclusive_group()
    wave.add_argument("--rid", nargs=8)
    wave.add_argument("--wave-json", type=Path, help='sealed JSON with split and eight ordered producer rids')
    p.add_argument("--overlap", action="store_true", help="qualify the native PD overlap loop and full B8 graph")
    p.add_argument("--port", type=int, default=31118)
    p.add_argument("--physical-rows", type=int)
    p.add_argument("--mem-fraction", type=float, default=.94)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if a.resident and (not a.overlap or a.physical_rows is not None):
        p.error("--resident requires --overlap and automatic native pool sizing")
    selected_split = None
    if a.wave_json:
        raw_wave = a.wave_json.read_bytes()
        wave_spec = json.loads(raw_wave)
        selected_split = wave_spec["split"]
        a.rid = wave_spec["rids"]
        if (selected_split not in ("train", "validation") or not isinstance(a.rid, list)
                or len(a.rid) != 8 or any(not isinstance(r, str) for r in a.rid) or len(set(a.rid)) != 8):
            p.error("wave JSON must select eight distinct TP4 producer IDs and a sealed split")
    if a.overlap and not a.wave_json:
        p.error("--overlap requires --wave-json to freeze identical inputs across arms")
    devices = a.devices.split(",")
    if len(devices) != 8 or len(set(devices)) != 8 or not all(i.isdecimal() for i in devices):
        p.error("provide eight distinct allocated device indices")
    archive = a.release / "tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != GRAPH_BUNDLE_SHA:
        raise ValueError("wrong graph qualification bundle")
    with tempfile.TemporaryDirectory() as work:
        with tarfile.open(archive) as bundle:
            bundle.extractall(work, filter="data")
        repair_wave(Path(work) / "import_wave.py")
        sys.path.insert(0, work)
        spec = importlib.util.spec_from_file_location("minimax_graph_b8", Path(work) / "run.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        # The historical B8 receiver derives a tiny physical pool from the eight
        # inputs when no quota is passed. Its None path uses live SGLang sizing.
        if a.physical_rows is None:
            runner.cohort.physical_rows = lambda entries: None
        os.environ["CUDA_VISIBLE_DEVICES"] = a.devices
        if a.elastic_config:
            configure(runner.base, a.elastic_config.resolve(strict=True), a.devices)
        if a.overlap:
            enable_overlap(runner)
        if a.resident:
            enable_resident(runner)
        if a.rid:
            runner.cohort.manifests = select_wave(runner.cohort.manifests, a.rid)
        if a.wave_json:
            old_validate = runner.cohort.validate
            def check_split(entries, *args):
                if any(entry['split'] != selected_split for entry in entries):
                    raise ValueError('sealed rows differ from requested wave split')
                return old_validate(entries, *args)
            runner.cohort.validate = check_split
        sys.argv = ["run.py", "--expected-n", "8", "--imports", str(a.capture.resolve()),
                    "--model", str(a.model.resolve()), "--sealed", str(a.sealed.resolve() / "requests.jsonl"),
                    "--sglang-python", str(a.sglang_python.resolve()), "--out", str(a.out.resolve()),
                    "--v5", str(a.release / "minimax-native-pd-waves-v5.tar.gz"),
                    "--consumer", str(a.release / "tp8_file_consumer_v1/tp8-file-consumer-v1.tar.gz"),
                    "--port", str(a.port), "--mem-fraction", str(a.mem_fraction)]
        if a.physical_rows is not None:
            sys.argv += ["--physical-rows", str(a.physical_rows)]
        if a.execute:
            sys.argv.append("--execute")
        runner.main()
        if a.wave_json:
            (a.out / 'selected-wave.sha256').write_text(hashlib.sha256(raw_wave).hexdigest())
        if a.execute:
            proof = json.loads((a.out / "complete.json").read_bytes())
            if (proof["actual_graph_replay"]["returned_replays"] not in ((56, 64) if a.overlap else (56,))
                    or proof["import_readbacks"] != 64 or proof["actual_B"] != 8):
                raise RuntimeError("TP8 B8 graph qualification failed")
            if a.reference:
                compare_reference(a.out, a.reference)


if __name__ == "__main__":
    main()
