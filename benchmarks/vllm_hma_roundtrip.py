"""Run a single real MiniMax r29 P -> SSD -> D qualification on an exclusive Linux TP8 host."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse
from urllib.request import urlopen


def capacity_idle():
    listing = subprocess.check_output(["nvidia-smi","--query-gpu=uuid","--format=csv,noheader"],text=True)
    ids = {s.strip() for s in listing.splitlines() if s.strip()}
    if len(ids) != 8 or any(not s.startswith("GPU-") for s in ids):
        raise RuntimeError("run inside an allocation exposing exactly eight non-MIG GPUs")
    listing = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid",
                                      "--format=csv,noheader,nounits"],text=True)
    return not any(line.partition(",")[0].strip() in ids for line in listing.splitlines())


def wait_idle(timeout):
    deadline=time.monotonic()+timeout
    while not capacity_idle():
        if time.monotonic()>=deadline:
            raise RuntimeError("allocated TP8 devices still have compute clients")
        time.sleep(2)


@contextlib.contextmanager
def service(cmd, url, out, timeout, *, wait_for_idle=wait_idle):
    addr=urlparse(url)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        probe.bind((addr.hostname,addr.port))
    with out.open("xb") as log:
        proc=subprocess.Popen(cmd,start_new_session=True,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+timeout
            while True:
                if proc.poll() is not None:
                    raise RuntimeError("service exited before readiness; consult "+str(out))
                try:
                    with urlopen(url+"/health",timeout=2) as r:
                        if r.status==200:
                            break
                except OSError:
                    pass
                if time.monotonic()>=deadline:
                    raise TimeoutError("service did not become ready")
                time.sleep(1)
            yield
        finally:
            def stop(sig):
                try:
                    os.killpg(proc.pid,sig)
                except ProcessLookupError:
                    pass
            stop(signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                stop(signal.SIGKILL)
                proc.wait(30)
            # Descendants may outlive the group leader.
            stop(signal.SIGKILL)
            wait_for_idle(120)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("argv","model","weights-manifest","input-ids","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--served-model",required=True)
    p.add_argument("--url",default="http://127.0.0.1:8000")
    p.add_argument("--tokens",type=int,default=8)
    p.add_argument("--startup-timeout",type=int,default=3600)
    a=p.parse_args()
    addr=urlparse(a.url)
    if os.name!="posix" or addr.hostname!="127.0.0.1" or not addr.port or a.tokens<2:
        p.error("requires Linux, an explicit loopback port and at least two requested outputs")
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=False)
    capture=a.out/"capture"
    target=a.out/"decoder"
    # Hash the actual immutable checkpoint provenance supplied alongside the mounted weights.
    identity=hashlib.sha256(a.weights_manifest.read_bytes()).hexdigest()
    base=[sys.executable,"-m"]
    args=["--model",str(a.model),"--argv",str(a.argv),"--checkpoint-sha256",identity]
    send=["--capture",str(capture),"--input-ids",str(a.input_ids),"--url",a.url,
          "--model",a.served_model,"--tokens",str(a.tokens)]
    reference=capture/"reference.json"
    wait_idle(1)
    with service(base+["benchmarks.vllm_hma_producer",*args,"--input-ids",str(a.input_ids),
                       "--out",str(capture),"--execute"],a.url,a.out/"prefill.log",a.startup_timeout):
        subprocess.run(base+["benchmarks.vllm_hma_decoder","capture-request",*send,"--out",str(reference)],check=True)
    with service(base+["benchmarks.vllm_hma_decoder","launch",*args,"--capture",str(capture),
                       "--out",str(target),"--execute"],a.url,a.out/"decode.log",a.startup_timeout):
        subprocess.run(base+["benchmarks.vllm_hma_decoder","decode-request",*send,"--reference",str(reference),
                             "--out",str(target/"compare.json")],check=True)
    (a.out/"complete.json").write_text(json.dumps(dict(engines_exited=True,eight_devices_idle=True,
         checkpoint_manifest_sha256=identity,matched_continuation_tokens=len(json.loads((target/"compare.json").read_bytes())["tokens"]))))


if __name__=="__main__":
    main()
