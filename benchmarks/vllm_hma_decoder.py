"""Launch or exercise the r29 B1 native SSD decode qualification."""
import argparse
from functools import wraps
import json
import os
from pathlib import Path
from urllib.request import Request,urlopen

from benchmarks.vllm_hma_producer import ids_hash
from benchmarks.vllm_hma_ssd import digest


def bind_worker(module):
    from benchmarks.vllm_hma_producer import pin_live_engine
    pin_live_engine()
    from benchmarks import vllm_hma_connector
    execute=module.GPUModelRunner.execute_model

    @wraps(execute)
    def wrapped(worker,*args,**kwargs):
        vllm_hma_connector.CURRENT_WORKER=worker
        return execute(worker,*args,**kwargs)
    module.GPUModelRunner.execute_model=wrapped


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    launch=sub.add_parser("launch")
    for name in ("capture","argv","out","model"):
        launch.add_argument("--"+name,type=Path,required=True)
    launch.add_argument("--checkpoint-sha256",required=True)
    launch.add_argument("--execute",action="store_true")
    for label in ("capture-request","decode-request"):
        send=sub.add_parser(label)
        for name in ("capture","input-ids","out"):
            send.add_argument("--"+name,type=Path,required=True)
        send.add_argument("--url",required=True)
        send.add_argument("--model",required=True)
        send.add_argument("--tokens",type=int,default=8)
        if label=="decode-request":
            send.add_argument("--reference",type=Path,required=True)
    a=p.parse_args()
    root=a.capture.resolve()
    job=json.loads((root/"job.json").read_bytes())
    if a.action=="launch":
        from benchmarks.pressure_service import set_option
        if (job["checkpoint_sha256"]!=a.checkpoint_sha256 or
                digest((a.model/"tokenizer.json").read_bytes())!=job["tokenizer_sha256"]):
            raise ValueError("receiver checkpoint or tokenizer differs")
        cmd=json.loads(a.argv.read_bytes())
        if any(x.split("=")[0] in ("--kv-transfer-config","--enable-prefix-caching") for x in cmd):
            raise ValueError("use the native r29 base argv without a competing connector or prefix caching")
        model_path=str(a.model.resolve())
        if "serve" in cmd and cmd.index("serve")+1 < len(cmd) and not cmd[cmd.index("serve")+1].startswith("-"):
            cmd[cmd.index("serve")+1]=model_path
        else:
            set_option(cmd,["--model"],model_path)
        set_option(cmd,["--max-num-seqs"],"1")
        set_option(cmd,["--tensor-parallel-size","--tp-size"],"8")
        cmd.extend(["--no-enable-prefix-caching","--kv-transfer-config",json.dumps(dict(
            kv_connector="MiniMaxSSDConnector",kv_connector_module_path="benchmarks.vllm_hma_connector",
            kv_role="kv_consumer"))])
        a.out.mkdir(parents=True,mode=0o700,exist_ok=False)
        (a.out/"launch.json").write_text(json.dumps(cmd))
        repo=Path(__file__).resolve().parents[1]
        env=dict(os.environ,VLLM_USE_V2_MODEL_RUNNER="1",VLLM_HMA_SSD_RESTORE=str(root),
                 VLLM_HMA_SSD_D_OUT=str(a.out.resolve()))
        env.pop("VLLM_HMA_SSD_CAPTURE",None)
        env["PYTHONPATH"]=os.pathsep.join([str(repo/"benchmarks/vllm_pd_probe"),str(repo),env.get("PYTHONPATH","")])
        if a.execute:
            os.execvpe(cmd[0],cmd,env)
        return
    ids=json.loads(a.input_ids.read_bytes())
    if ids_hash(ids)!=job["input_ids_sha256"] or a.tokens<2:
        raise ValueError("wrong sealed prompt or output budget")
    decode=a.action=="decode-request"
    if decode:
        ref=json.loads(a.reference.read_bytes())
        if ref["input_ids_sha256"]!=job["input_ids_sha256"] or ref["budget"]!=a.tokens:
            raise ValueError("different native reference")
        boundary=json.loads((root/"complete.json").read_bytes())["first_token"]
        if ref["tokens"][0]!=boundary:
            raise ValueError("P output boundary mismatch")
        ids=ids+[boundary]
    body=dict(model=a.model,prompt=ids,temperature=0,max_tokens=a.tokens-int(decode),return_token_ids=True)
    with urlopen(Request(a.url.rstrip("/")+"/v1/completions",json.dumps(body).encode(),
                         {"Content-Type":"application/json"}),timeout=3600) as response:
        tokens=json.load(response)["choices"][0]["token_ids"]
    if not tokens:
        raise ValueError("empty native completion")
    complete=json.loads((root/"complete.json").read_bytes())
    if decode:
        if [boundary]+tokens!=ref["tokens"]:
            raise ValueError("imported suffix differs from native P reference")
        for rank in range(8):
            r=json.loads((a.out.parent/f"loaded-rank-{rank}.json").read_bytes())
            if r!=dict(loaded_prompt_tokens=job["prompt_tokens"],scheduled_tokens=1,first_token=boundary,
                       resident_and_index_regions=120):
                raise ValueError("wrong rank import receipt")
    elif tokens[0]!=complete["first_token"]:
        raise ValueError("P rank boundary differs from HTTP completion")
    with a.out.open("x") as f:
        json.dump(dict(tokens=tokens,input_ids_sha256=job["input_ids_sha256"],budget=a.tokens),f)


if __name__=="__main__":
    main()
