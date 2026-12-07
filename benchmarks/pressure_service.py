"""Launch a dedicated native pressure service from an operator-verified argv JSON."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import sys


def set_option(argv, names, value):
    matches = [i for i, arg in enumerate(argv) if arg.split("=")[0] in names]
    if len(matches) > 1:
        raise ValueError(f"duplicate {names[0]}")
    if not matches:
        argv.extend([names[0], value])
    else:
        i = matches[0]
        if "=" in argv[i]:
            argv[i] = names[0] + "=" + value
        elif i+1 == len(argv) or argv[i+1].startswith("--"):
            raise ValueError(f"missing {names[0]} value")
        else:
            argv[i+1] = value


def pop_option(argv, names):
    for i, arg in enumerate(argv):
        key, sep, value = arg.partition("=")
        if key in names:
            if not sep and (i + 1 == len(argv) or argv[i+1].startswith("--")):
                raise ValueError(f"missing {key} value")
            value = value if sep else argv[i+1]
            del argv[i:i + (1 if sep else 2)]
            if any(v.split("=")[0] in names for v in argv):
                raise ValueError(f"duplicate {key}")
            return value


def graph_options(cmd, engine, target):
    sizes = [1 << i for i in range(target.bit_length()) if (1 << i) < target] + [target]
    if engine == "vllm":
        if any(x.startswith(("--compilation-config.", "--cudagraph-capture-sizes",
                             "--max-cudagraph-capture-size", "--cuda-graph-sizes"))
               or (x.startswith("-O") and x != "-O") for x in cmd):
            raise ValueError("normalize compilation overrides into one --compilation-config JSON object")
        raw = pop_option(cmd, {"--compilation-config", "-O"})
        cfg = json.loads(raw) if raw else {}
        if not isinstance(cfg, dict):
            raise ValueError("supply explicit compilation-config JSON")
        cfg.update(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes,
                   max_cudagraph_capture_size=target)
        cmd.extend(["--compilation-config", json.dumps(cfg)])
    else:
        if any(x.split("=")[0] in {"--cuda-graph-bs", "--cuda-graph-max-bs"} for x in cmd):
            raise ValueError("normalize legacy graph size flags into --cuda-graph-config")
        raw = pop_option(cmd, {"--cuda-graph-config"})
        cfg = json.loads(raw) if raw else {}
        cfg["decode"] = dict(cfg.get("decode", {}), backend="full", bs=sizes)
        cfg["prefill"] = {"backend": "disabled"}
        cmd[:] = [x for x in cmd if x != "--disable-prefill-cuda-graph"]
        cmd.extend(["--cuda-graph-config", json.dumps(cfg)])
    return sizes

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=["sglang", "vllm"], required=True)
    p.add_argument("--argv", type=Path, required=True)
    p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--max-tokens", type=int, required=True)
    p.add_argument("--requests", type=int, help="defaults to the sealed cohort size")
    p.add_argument("--measured-max-total-tokens", type=int)
    p.add_argument("--capacity-evidence", type=Path)
    p.add_argument("--model-alias", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    cmd = json.loads(args.argv.read_bytes())
    if not isinstance(cmd, list) or not cmd or not all(isinstance(x,str) and x for x in cmd):
        p.error("supply the worker's native executable and arguments as a JSON array")
    rows = [json.loads(line) for line in args.workload.read_bytes().splitlines()]
    n = args.requests or len(rows)
    if not 0 < n <= len(rows) or args.max_tokens < 1:
        p.error("invalid cohort or output budget")
    context = max(len(r["input_ids"]) for r in rows) + args.max_tokens
    vllm = args.engine == "vllm"
    if any(x.split("=")[0] in ("--enforce-eager", "--disable-cuda-graph", "--disaggregation-mode")
           for x in cmd):
        p.error("use the validated native non-PD graph service argv")
    removed = pop_option(cmd, {"--max-total-tokens"})
    evidence = None
    if args.measured_max_total_tokens is not None or args.capacity_evidence:
        if vllm or not args.capacity_evidence or not args.measured_max_total_tokens or args.measured_max_total_tokens < 1:
            p.error("measured physical row cap requires SGLang, positive rows, and a capacity evidence file")
        evidence = hashlib.sha256(args.capacity_evidence.read_bytes()).hexdigest()
        cmd.extend(["--max-total-tokens", str(args.measured_max_total_tokens)])
    sizes = graph_options(cmd, args.engine, n)
    set_option(cmd, ["--tensor-parallel-size","--tp-size"], "8")
    set_option(cmd, ["--max-num-seqs"] if vllm else ["--max-running-requests"], str(n))
    set_option(cmd, ["--max-model-len"] if vllm else ["--context-length"], str(context))
    set_option(cmd, ["--served-model-name"], args.model_alias)
    env = dict(os.environ)
    env.pop("HISPARSE_PRESSURE_ENGINE", None)
    env.pop("HISPARSE_PRESSURE_TRACE", None)
    if args.diagnostic:
        probe = Path(__file__).resolve().parent / "pressure_probe"
        env.update(HISPARSE_PRESSURE_ENGINE=args.engine, HISPARSE_PRESSURE_TRACE=str(args.out.resolve()),
                   PYTHONPATH=str(probe)+os.pathsep+env.get("PYTHONPATH",""))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"launch.json").write_text(json.dumps(dict(command=cmd, requested_batch=n, context=context,
        graph_buckets=sizes, batch_source="--requests" if args.requests else "sealed cohort size",
        inherited_total_cap_removed=removed, explicit_total_cap=args.measured_max_total_tokens,
        capacity_evidence_sha256=evidence, base_argv_sha256=hashlib.sha256(args.argv.read_bytes()).hexdigest(),
        workload_sha256=hashlib.sha256(args.workload.read_bytes()).hexdigest(), diagnostic=args.diagnostic, engine=args.engine),indent=2))
    if args.execute:
        os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()
