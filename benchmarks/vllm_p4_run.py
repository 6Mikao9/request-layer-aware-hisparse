"""Plan and execute a fresh r29 MiniMax TP4 batch capture inside its native Linux container."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from benchmarks.pressure_service import pop_option, set_option
from benchmarks.vllm_hma_batch_producer import configure_p
from benchmarks.vllm_hma_producer import ids_hash, producer_command
from benchmarks.vllm_minimax_host import validate_receipts
from benchmarks.vllm_minimax_repack import check_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)


def budget_argv(argv, total):
    cmd=list(argv)
    full=pop_option(cmd, {"--attention-config"})
    names={"--attention-config.hisparse_config","--attention-config.hisparse-config"}
    nested=pop_option(cmd,names)
    if full is None and nested is None:
        raise ValueError("expected native HiSparse attention config in verified argv")
    cfg=json.loads(full) if full else {}
    if nested and "hisparse_config" in cfg:
        raise ValueError("ambiguous HiSparse configuration")
    hs=json.loads(nested) if nested else cfg.get("hisparse_config")
    if not isinstance(hs,dict):
        raise ValueError("expected native hisparse_config object")
    hs["host_pool_gib"]=total
    cfg["hisparse_config"]=hs
    cmd.extend(["--attention-config",json.dumps(cfg,separators=(",",":"))])
    return cmd


def geometry_from_log(path):
    from benchmarks.vllm_hma_geometry import MINIMAX
    strides=set(map(int,re.findall(r"HiSparse HMA: (?:shared|private) host pool,[^\n]*?\(\d+ blocks, (\d+)-byte stride\)",
                                   path.read_text(encoding="utf8",errors="replace"))))
    if len(strides)!=1:
        raise ValueError("need a unique r29 HMA host block stride in the prior MiniMax TP4 log")
    stride=strides.pop()
    page,rem=divmod(stride,MINIMAX.layers*MINIMAX.main_width)
    if rem or page<=0:
        raise ValueError("host stride does not match the MiniMax 60-layer BF16 per-head layout")
    return dict(groups=[["host",page]],host_stride=stride)


def plan(model, argv, workload, weights, out, batch, head_gib, devices, port, alias, pool_geometry=None, host_layout_log=None):
    if out.exists() or batch not in (2,4) or (head_gib is not None and (not math.isfinite(head_gib) or head_gib<=0)):
        raise ValueError("require new output, B2/B4 and positive GiB per KV head")
    if len(devices.split(","))!=4 or len(set(devices.split(",")))!=4 or not 0<port<65536 or not alias:
        raise ValueError("supply four distinct visible devices, port and served alias")
    model=model.resolve(strict=True)
    check_model(model)
    cmd=json.loads(argv.read_bytes())
    for k,v in (("--host","127.0.0.1"),("--port",str(port)),("--served-model-name",alias),
                ("--distributed-executor-backend","mp")):
        set_option(cmd,[k],v)
    hashes=[]
    lengths=[]
    with workload.open(encoding="utf8") as f:
        for line in f:
            ids=json.loads(line)["input_ids"]
            if not isinstance(ids,list) or not ids or any(type(n) is not int or n<0 for n in ids):
                raise ValueError("invalid matched input")
            hashes.append(ids_hash(ids))
            lengths.append(len(ids))
    if len(hashes)<batch or len(set(hashes))!=len(hashes):
        raise ValueError("need a full initial batch of distinct matched inputs")
    sizing=None
    if pool_geometry and host_layout_log:
        raise ValueError("select one native host geometry source")
    if pool_geometry or host_layout_log:
        g=json.loads(pool_geometry.read_bytes()) if pool_geometry else geometry_from_log(host_layout_log)
        pages=[n for kind,n in g["groups"] if kind=="host"]
        if len(pages)!=1 or pages[0]<=0 or g["host_stride"]<=0:
            raise ValueError("expected one native MiniMax host source group")
        blocks=max(1+sum((n+513+pages[0]-1)//pages[0] for n in lengths[i:i+batch])
                   for i in range(0,len(lengths),batch))
        minimum=blocks*g["host_stride"]
        if head_gib is None:
            head_gib=math.ceil(minimum/2**20)/1024
        elif int(head_gib*2**30)<minimum:
            raise ValueError("head budget below the full planned batch")
        sizing=dict(host_page_tokens=pages[0],host_stride=g["host_stride"],required_blocks=blocks,
                    required_bytes_per_head=minimum)
    if head_gib is None:
        raise ValueError("supply prior r29 --pool-geometry or an explicit --head-gib")
    cmd=budget_argv(cmd,head_gib*4)
    effective=producer_command(cmd,model,4)
    configure_p(effective,max(lengths)+513,batch)
    files=[argv,workload,weights,model/"config.json",model/"tokenizer.json"]
    if pool_geometry:
        files.append(pool_geometry)
    if host_layout_log:
        files.append(host_layout_log)
    return dict(host_sizing=sizing,schema="minimax-p4-batch-v1",model=str(model),workload=str(workload.resolve()),
                weights_manifest=str(weights.resolve()),out=str(out.resolve()),batch=batch,devices=devices,
                head_gib=head_gib,total_host_gib=4*head_gib,port=port,alias=alias,input_hashes=hashes,
                files={str(p.resolve()):sha(p) for p in files},argv=cmd,effective_command=effective)


def identity(path, expected):
    if sha(path)!=expected:
        raise ValueError("execution plan SHA differs")
    p=json.loads(path.read_bytes())
    if p["schema"]!="minimax-p4-batch-v1" or any(sha(k)!=v for k,v in p["files"].items()):
        raise ValueError("source argv, matched workload, checkpoint metadata or weights manifest changed")
    return p


def execute(path, expected, startup_seconds, trace_boundary=False, *,
            allow_output_differences=False, skip_auxiliary_repeat=False):
    p=identity(path,expected)
    trace_active=trace_boundary or os.environ.get("VLLM_HMA_TRACE_BOUNDARY")=="1"
    if trace_active and skip_auxiliary_repeat:
        raise ValueError("boundary tracing requires the auxiliary original-prompt repeat")
    out=Path(p["out"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",p["port"]))
    out.mkdir(parents=True,exist_ok=False,mode=0o700)
    save(out/"execution.json",dict(plan_sha256=expected,plan=p,trace_boundary=trace_active,
                                  allow_output_differences=allow_output_differences,
                                  skip_auxiliary_repeat=skip_auxiliary_repeat))
    argv=out/"input-argv.json"
    save(argv,p["argv"])
    capture=out/"capture"
    url=f"http://127.0.0.1:{p['port']}"
    flags=["--out",str(capture),"--producer-batch-size",str(p["batch"]),"--output-policy","fixed-512",
           "--reference-mode","native-continuation"]
    if not skip_auxiliary_repeat:
        flags.extend(["--cross-check-first","--cross-check-method","original-prompt"])
    if allow_output_differences:
        flags.append("--allow-output-differences")
    driver=[sys.executable,"-m","benchmarks.vllm_hma_batch_producer"]
    launch=[*driver,"launch",*flags,"--tp","4","--argv",str(argv),"--model",p["model"],
            "--weights-manifest",p["weights_manifest"],"--workload",p["workload"],"--execute"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=p["devices"])
    if trace_boundary:
        env["VLLM_HMA_TRACE_BOUNDARY"]="1"
    with (out/"worker.log").open("xb") as log:
        worker=subprocess.Popen(launch,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            start=time.monotonic()
            while True:
                if worker.poll() is not None:
                    raise RuntimeError("worker exited during startup; inspect worker.log")
                try:
                    with urlopen(url+"/v1/models",timeout=2) as reply:
                        aliases={row["id"] for row in json.load(reply)["data"]}
                    if p["alias"] in aliases:
                        break
                except (OSError,URLError):
                    pass
                if time.monotonic()-start>=startup_seconds:
                    raise TimeoutError("TP4 startup deadline exceeded")
                time.sleep(1)
            real=json.loads((capture/"launch.json").read_bytes())
            if real["command"]!=p["effective_command"]:
                raise ValueError("live command differs from sealed execution plan")
            proof=validate_receipts(capture,4)
            if proof["configured_total_bytes"]!=int(p["total_host_gib"]*2**30):
                raise ValueError("resolved host allocation differs from plan")
            for rank in range(4):
                g=json.loads((capture/f"p-capacity-rank-{rank}.json").read_bytes())
                sizing=p["host_sizing"]
                if sizing and ([n for kind,n in g["groups"] if kind=="host"]!=[sizing["host_page_tokens"]]
                               or g["host_stride"]!=sizing["host_stride"] or g["host_blocks"]<sizing["required_blocks"]):
                    raise ValueError("real worker host geometry differs from plan")
            save(out/"verified-host.json",proof)
            subprocess.run([*driver,"capture",*flags,"--url",url,"--served-model",p["alias"]],env=env,check=True)
            complete=capture/"cohort.json"
            prefix=capture/"completed-cohort.json"
            result=json.loads((complete if complete.exists() else prefix).read_bytes()) if prefix.exists() else []
            actual=[Path(e["capture"]).name for e in result]
            if actual!=p["input_hashes"][:len(actual)] or (complete.exists() and actual!=p["input_hashes"]):
                raise ValueError("sealed cohort differs from planned input order")
            if not complete.exists() and not (capture/"STOP_AFTER_CURRENT").exists():
                raise RuntimeError("incomplete capture without a requested stop")
            save(out/("complete.json" if complete.exists() else "stopped.json"),
                 dict(plan_sha256=expected,completed=len(actual),capture=str(capture),
                      cohort_sha256=sha(complete) if complete.exists() else None,host=proof))
        finally:
            if worker.poll() is None:
                os.killpg(worker.pid,signal.SIGTERM)
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid,signal.SIGKILL)
                    worker.wait()


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    create=sub.add_parser("plan")
    for opt in ("model","argv","workload","weights","out","plan"):
        create.add_argument("--"+opt,type=Path,required=True)
    create.add_argument("--batch",type=int,choices=(2,4),required=True)
    create.add_argument("--head-gib",type=float,help="GiB per distinct head; total envelope is four times this value")
    create.add_argument("--pool-geometry",type=Path,help="native p-capacity-rank-0.json for automatic page-rounded sizing")
    create.add_argument("--host-layout-log",type=Path,help="finished native MiniMax BF16 TP4 worker log with the HMA host block stride")
    create.add_argument("--devices",required=True)
    create.add_argument("--port",type=int,required=True)
    create.add_argument("--alias",required=True)
    run=sub.add_parser("execute")
    run.add_argument("--plan",type=Path,required=True)
    run.add_argument("--sha256",required=True)
    run.add_argument("--trace-boundary",action="store_true",help="trace native P original/repeat k=0,1 and compare all first-request KV")
    run.add_argument("--allow-output-differences",action="store_true",
                     help="record auxiliary output differences and preserve the original native continuation")
    run.add_argument("--skip-auxiliary-repeat",action="store_true",
                     help="capture the original native continuation without the auxiliary original-prompt repeat")
    run.add_argument("--startup-seconds",type=int,default=1800)
    a=vars(parser.parse_args())
    action=a.pop("action")
    path=a.pop("plan")
    if action=="plan":
        data=plan(**a)
        if path.resolve().is_relative_to(Path(data["out"])):
            parser.error("save plan outside the fresh execution directory")
        path.parent.mkdir(parents=True,exist_ok=True)
        save(path,data)
        print(sha(path))
    else:
        execute(path,a["sha256"],a["startup_seconds"],a["trace_boundary"],
                allow_output_differences=a["allow_output_differences"],
                skip_auxiliary_repeat=a["skip_auxiliary_repeat"])


if __name__=="__main__":
    main()
