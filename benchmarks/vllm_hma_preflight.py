"""CPU source/ABI preflight against the selected vLLM checkout; imports no CUDA runtime."""
import argparse
import ast
from pathlib import Path
from types import SimpleNamespace
import json

from benchmarks.vllm_hma_producer import ids_hash


def parsed(path):
    return ast.parse(path.read_bytes())


def method(tree,cls,name):
    owner=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==cls)
    return next(x for x in owner.body if isinstance(x,ast.FunctionDef) and x.name==name)


def compile_methods():
    impl=parsed(Path(__file__).with_name("vllm_hma_connector.py"))
    env={"ids_hash":ids_hash,"Load":lambda rid:SimpleNamespace(rid=rid)}
    for name in ("get_num_new_matched_tokens","update_state_after_alloc","build_connector_meta"):
        fn=method(impl,"MiniMaxSSDConnector",name)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<connector-method>","exec"),env)
    return env


def boundary_case(n,scheduled=1):
    funcs=compile_methods()
    ids=[21]*n
    ident=SimpleNamespace(first_token=7,prompt_tokens=n,input_ids_sha256=ids_hash(ids))
    self=SimpleNamespace(ident=ident,pending=None)
    request=SimpleNamespace(prompt_token_ids=ids+[7],request_id="qualification",hisparse_host_import=False)
    matched,async_load=funcs["get_num_new_matched_tokens"](self,request,0)
    funcs["update_state_after_alloc"](self,request,None,matched)
    result=funcs["build_connector_meta"](self,SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=request.request_id,num_computed_tokens=matched)],
        num_scheduled_tokens={request.request_id:scheduled}))
    if result.rid!=request.request_id or matched!=n or async_load or len(request.prompt_token_ids)-matched!=1:
        raise ValueError("wrong external prefix accounting")
    return n


def preflight(root):
    base=parsed(root/"distributed/kv_transfer/kv_connector/v1/base.py")
    impl=parsed(Path(__file__).with_name("vllm_hma_connector.py"))
    for cls,name in [("KVConnectorBase_V1",n) for n in
                     ("get_num_new_matched_tokens","update_state_after_alloc","build_connector_meta","start_load_kv","register_kv_caches")
                     ]+[("SupportsHMA","request_finished_all_groups")]:
        parent=method(base,cls,name)
        child=method(impl,"MiniMaxSSDConnector",name)
        if [a.arg for a in parent.args.args]!=[a.arg for a in child.args.args]:
            raise ValueError("changed connector signature: "+name)
    scheduler=ast.unparse(parsed(root/"v1/core/sched/scheduler.py"))
    for contract in ("num_new_tokens = request.num_tokens - num_computed_tokens",
                     "num_new_local_computed_tokens + num_external_computed_tokens",
                     "self.connector.update_state_after_alloc(request, self.kv_cache_manager.get_blocks(request_id), num_external_computed_tokens)"):
        if contract not in scheduler:
            raise ValueError("changed scheduler external-prefix contract: "+contract)
    multi=parsed(root/"distributed/kv_transfer/kv_connector/v1/multi_connector.py")
    for name in ("register_kv_caches","bind_connector_metadata","start_load_kv"):
        fn=ast.unparse(method(multi,"MultiConnector",name))
        if "_connectors" not in fn or f"c.{name}(" not in fn:
            raise ValueError("changed multi-connector fanout: "+name)
    glue=ast.unparse(parsed(root/"distributed/kv_transfer/kv_connector/v1/hisparse/connector.py"))
    if "[connector, hisparse_connector]" not in glue:
        raise ValueError("changed native HiSparse delegation order")
    runner=parsed(root/"v1/worker/gpu/model_runner.py")
    full=[node for node in ast.walk(method(runner,"GPUModelRunner","execute_model")) if isinstance(node,ast.If)
          and "CUDAGraphMode.FULL" in ast.unparse(node.test) and "run_fullgraph" in ast.unparse(node)]
    if len(full)!=1:
        raise ValueError("cannot identify full-graph branch")
    for statements,replay in ((full[0].body,"run_fullgraph"),(full[0].orelse,"run_pw_graph")):
        branch=ast.unparse(ast.Module(body=statements,type_ignores=[]))
        if branch.count("self.kv_connector.pre_forward(")!=1 or branch.index("pre_forward(")>branch.index(replay+"("):
            raise ValueError("connector must run once before native graph replay")
    for n in (127,128,129):
        boundary_case(n)
    return {"source_abi":"passed","tested_prompt_lengths":[127,128,129],"scheduled_boundary_tokens":1}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("vllm_root",type=Path)
    print(json.dumps(preflight(p.parse_args().vllm_root)))
