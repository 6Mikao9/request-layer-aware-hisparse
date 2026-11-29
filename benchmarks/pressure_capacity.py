"""Read a live pressure arm's limits inside its allocated container."""
import argparse
import json
from pathlib import Path
import re
from urllib.request import urlopen


def collect(plan, info, log, page, logical=None):
    if plan["engine"] == "vllm":
        if type(logical) is not int or logical < 1:
            raise ValueError("vLLM hybrid requires actual logical allocator rows from all TP ranks")
        rows = logical
        config = info["data"][0]
        context = int(config["max_model_len"])
        active = plan["requested_batch"]
    else:
        def values(obj, key):
            if isinstance(obj, list):
                return [v for x in obj for v in values(x,key)]
            if isinstance(obj, dict):
                return ([obj[key]] if type(obj.get(key)) is int else []) + [
                    v for x in obj.values() for v in values(x,key)]
            return []
        active = min(values(info,"max_running_requests"))
        contexts = values(info,"context_length")
        context = min(contexts) if contexts else plan["context"]
        backing = values(info,"logical_token_slots")
        if not backing and logical is None:
            raise ValueError("supply actual logical rows from the HiSparse backing allocator")
        rows = min(backing) if backing else logical
    return dict(max_running_requests=min(active,plan["requested_batch"]), logical_token_slots=min(rows,logical or rows),
                context_length=context,page_size=page)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--launch",type=Path,required=True)
    p.add_argument("--url",required=True)
    p.add_argument("--page-size",type=int,required=True)
    p.add_argument("--log",type=Path)
    p.add_argument("--logical-rows",type=int)
    p.add_argument("--rank-capacities", type=Path, help="live allocator snapshot JSON with ranks 0..7 and logical_token_slots")
    a=p.parse_args()
    plan=json.loads(a.launch.read_bytes())
    if plan["engine"] == "vllm":
        if not a.rank_capacities or a.logical_rows is not None:
            p.error("vLLM hybrid requires --rank-capacities from its logical allocator")
        evidence = json.loads(a.rank_capacities.read_bytes())
        ranks = evidence["ranks"]
        if len(ranks) != 8 or {x["rank"] for x in ranks} != set(range(8)) or any(
            type(x["logical_token_slots"]) is not int or x["logical_token_slots"] < 1 for x in ranks
        ) or evidence.get("role") != "logical_backing":
            p.error("expected logical_backing rows for all eight TP ranks")
        a.logical_rows = min(x["logical_token_slots"] for x in ranks)
    endpoint="/v1/models" if plan["engine"]=="vllm" else "/server_info"
    with urlopen(a.url.rstrip("/")+endpoint,timeout=10) as r:
        info=json.load(r)
    print(json.dumps(collect(plan,info,a.log.read_text(errors="replace") if a.log else "",a.page_size,a.logical_rows)))


if __name__=="__main__":
    main()
