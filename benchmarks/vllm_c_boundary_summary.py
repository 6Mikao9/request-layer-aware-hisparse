"""Read staged vLLM C boundary runs as aggregate-only public JSON."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from benchmarks.vllm_hma_wave import compact_graph_evidence
from benchmarks.vllm_native_dispatch import SCHEMA, read_rank_graph, validate_dispatch


def _number(record,key,minimum=0):
    value=record[key]
    if type(value) is not int or value<minimum:
        raise ValueError(f"invalid aggregate field {key}")
    return value


def _digest(value):
    if not isinstance(value,str) or not re.fullmatch(r"[0-9a-f]{64}",value):
        raise ValueError("invalid run identity digest")
    return value


def _launch_context(argv):
    if not isinstance(argv,list) or any(not isinstance(arg,str) for arg in argv):
        raise ValueError("invalid native launch argv")
    values=[]
    for index,arg in enumerate(argv):
        if arg=="--max-model-len":
            values.append(argv[index+1] if index+1<len(argv) else "")
        elif arg.startswith("--max-model-len="):
            values.append(arg.split("=",1)[1])
    if len(values)!=1 or not values[0].isdecimal() or int(values[0])<=0:
        raise ValueError("expected exactly one positive native launch context")
    return int(values[0])


def _placement(row,batch):
    fields=("requests","resident_manager_pages","host_only_manager_pages","requests_with_host_only_pages")
    clean={field:_number(row,field) for field in fields}
    if (clean["requests"]!=batch or clean["requests_with_host_only_pages"]>batch
            or (clean["host_only_manager_pages"]>0)!=(clean["requests_with_host_only_pages"]>0)):
        raise ValueError("invalid settled prompt placement")
    return clean


def _staged(root,evidence,batch):
    trace=evidence["staged_admission"]
    events=[json.loads(line) for line in (root/"staged-admission.jsonl").read_bytes().splitlines()]
    snapshots=[row for row in events if row["event"]=="prompt_placement"]
    terminals=[row for row in events if row["event"]=="trace_complete"]
    if (snapshots!=trace["prompt_placement_snapshots"] or len(terminals)!=1
            or terminals[0]!=trace["trace_complete"] or not snapshots
            or any(row["event"]=="admission_stalled" for row in events)):
        raise ValueError("staged evidence does not match its completed trace")
    if events[-1] is not terminals[0]:
        raise ValueError("staged trace records follow its terminal marker")
    native=evidence.get("native_dispatch")
    max_ordinal=native["scheduler_rounds"] if native else 512
    snapshots_public=[]
    previous=0
    paths=evidence["import_placement_paths"]
    initial_resident=_number(paths,"native-resident")
    initial_host=_number(paths,"native-host")
    if initial_resident+initial_host!=batch:
        raise ValueError("initial placement does not account for all requests")
    for row in snapshots:
        ordinal=_number(row,"before_dispatch_round" if native else "before_decode_ordinal",1)
        if (not previous<ordinal<=max_ordinal or previous==0 and ordinal!=1
                or row["decode_barrier_released"] is not True or row["verified"]!=batch
                or row["initial_native_resident"]!=initial_resident or row["initial_native_host"]!=initial_host):
            raise ValueError("nonconsecutive or incomplete wave placement evidence")
        snapshots_public.append(dict(before_decode_ordinal=row["before_decode_ordinal"],
                                     completed_eviction_pages=_number(row,"completed_eviction_pages"),
                                     **_placement(row["placement"],batch)))
        if native:
            snapshots_public[-1]["before_dispatch_round"]=ordinal
        previous=ordinal
    terminal=terminals[0]
    after=terminal["after_native_output"]
    if ((native is None and terminal["scheduled_decode_ordinals"]!=512) or terminal["verified"]!=batch
            or after["requests_remaining"]!=0
            or any(type(value) is not bool for value in
                   (terminal["pending_native_work"],after["pending_native_work"]))):
        raise ValueError("staged trace lacks complete native execution evidence")
    end=terminal["final_prompt_placement"]
    first_host=next((row["before_decode_ordinal"] for row in snapshots_public
                     if row["host_only_manager_pages"]>0),None)
    first_mixed=next((row["before_decode_ordinal"] for row in snapshots_public
                      if row["host_only_manager_pages"]>0 and row["resident_manager_pages"]>0),None)
    return dict(initial_import_paths=dict(native_resident=initial_resident,native_host=initial_host),
                prompt_placement_snapshots=snapshots_public,
                first_snapshot_with_host_only_before_d_ordinal=first_host,
                first_snapshot_with_mixed_prompt_before_d_ordinal=first_mixed,
                final_confirmed_prompt_placement=_placement(end,batch) if end is not None else None,
                completed_eviction_pages=_number(terminal,"completed_eviction_pages"),
                pending_native_work_at_last_schedule=terminal["pending_native_work"],
                pending_native_work_after_output=after["pending_native_work"],
                scheduled_decode_steps=terminal["scheduled_decode_ordinals"],
                placement_scope="Imported prompt history in shared scheduler page tables. "
                                "New decode KV and independent TP rank misses were not measured.")


def _native_graph(root,evidence,batch,tp):
    events=[json.loads(line) for line in (root/"staged-admission.jsonl").read_bytes().splitlines()]
    dispatches,actual=validate_dispatch(events,batch)
    wave=json.loads((root/"wave.json").read_bytes())
    if len(wave)!=batch or not all(row.get("native_dispatch") is True for row in wave):
        raise ValueError("missing native dispatch launch cohort")
    cohort={row["sha"]:ordinal for ordinal,row in enumerate(wave,1)}
    ranks=[]
    for rank in range(tp):
        mapping={
            path.name.split("-")[1]:cohort[json.loads(path.read_bytes())["key"]]
            for path in root.glob(f"import-*-{rank}.json")
        }
        if set(mapping.values())!=set(range(1,batch+1)) or len(mapping)!=batch:
            raise ValueError("incomplete native rank import mapping")
        ranks.append(read_rank_graph(root,rank,mapping,dispatches))
    actual["ranks"]=ranks
    if json.loads(json.dumps(actual))!=evidence["native_dispatch"]:
        raise ValueError("native dispatch receipts differ from the completed report")
    return actual


def _client(timing,batch,warm,steps):
    cadence=timing["client_cadence"]
    if (cadence["batch"],cadence["warm"],cadence["steps"],timing["observed_tokens"])!=(batch,warm,steps,batch*steps):
        raise ValueError("client measurement does not match its timed window")
    seconds=cadence["whole_window_seconds"]
    output=dict(measured_d_tokens=batch*steps,whole_window_seconds=seconds,
                coalesced_updates=_number(cadence,"measured_coalesced_updates"),
                observed_request_intervals=_number(cadence,"observed_request_intervals"))
    if "actual_window_received_tokens" in cadence:
        output.update(
            throughput_basis=cadence["whole_window_metric_kind"],
            actual_window_received_tokens=cadence["actual_window_received_tokens"],
            actual_window_received_tokens_s=cadence["actual_window_received_tokens_s"],
        )
    if seconds is None:
        return dict(output,mean_wave_tpot_ms=None,decode_tokens_per_second=None)
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError("invalid client window duration")
    tpot=seconds*1000/steps
    tokens_per_second=batch*steps/seconds
    if (not math.isclose(timing["client_wave_tpot_ms"],tpot)
            or not math.isclose(timing["client_decode_tokens_s"],tokens_per_second)):
        raise ValueError("published client TPOT or throughput differs from its window")
    return dict(output,mean_wave_tpot_ms=tpot,decode_tokens_per_second=tokens_per_second)


def read_run(root):
    root=Path(root)
    filenames=("complete.json","performance-complete.json")
    present=[name for name in filenames if (root/name).is_file()]
    if len(present)!=1:
        raise ValueError("expected one completed C clean report")
    name=present[0]
    report=json.loads((root/name).read_bytes())
    evidence,timing=report["evidence"],report["timing"]
    tp,batch=_number(evidence,"tp",1),_number(timing,"batch",1)
    warm,steps=_number(timing,"warm_tokens",1),_number(timing,"intervals",1)
    if (report["mode"]!="clean" or report["output_policy"]!="fixed-512" or report["max_tokens"]!=512
            or tp!=4 or evidence["cache_mode"]!="hybrid" or evidence["native_hisparse_enabled"] is not True
            or evidence["import_placement"]!="auto" or evidence["requests"]!=batch
            or evidence["rank_imports"]!=tp*batch or evidence["staged_admission"] is None):
        raise ValueError("expected staged native TP4 C clean evidence")
    native=report.get("dispatch_schema") == SCHEMA
    if (report.get("dispatch_schema") not in (None,SCHEMA)
            or native!=("native_dispatch" in evidence) or (native and (warm,steps)!=(32,256))):
        raise ValueError("native dispatch schema or output window differs")
    placement=_staged(root,evidence,batch)
    host_rows=evidence["host_only_layer_rows_per_rank"]
    if len(host_rows)!=tp or any(type(value) is not int or value<0 for value in host_rows):
        raise ValueError("invalid initial rank import placement")
    if native:
        graph_summary=_native_graph(root,evidence,batch,tp)
    else:
        canon=None
        graph,steady,startup=[],[],[]
        for rank in range(tp):
            receipt=json.loads((root/f"clean-decode-{rank}.json").read_bytes())
            full,after_warm=compact_graph_evidence(receipt,rank,batch,warm,steps)
            if canon is None:
                canon=receipt["steps"]
            elif receipt["steps"]!=canon:
                raise ValueError("different rank compact decode traces")
            graph.append(full)
            steady.append(after_warm)
            startup.append(receipt["startup_steps_excluded"])
        if (evidence["full_batch_graph_steps_per_rank"]!=graph[0]
                or evidence["pure_decode_steps_per_rank"]!=[512]*tp
                or evidence["steady_graph_steps_after_32_per_rank"]!=steady
                or evidence["startup_steps_excluded_per_rank"]!=startup
                or evidence["measured_graph_steps_per_rank"]!=steps):
            raise ValueError("compact graph receipts differ from the completed report")
        graph_summary=dict(decode_steps_per_rank=[512]*tp,full_batch_graph_steps_per_rank=graph,
                           post_warm_graph_steps_per_rank=steady,measured_first_d_ordinal=warm+1,
                           measured_last_d_ordinal=warm+steps,measured_full_graph_steps_per_rank=[steps]*tp,
                           excluded_startup_steps_per_rank=startup)

    comparison=report["output_comparison"]
    divergent=_number(comparison,"divergent_requests")
    first=comparison["first_differing_ordinal"]
    auxiliary=len(report["producer_auxiliary_differences"])
    if (divergent>batch or auxiliary>batch or comparison["exact_match"] is not (divergent==0)
            or (divergent==0 and first is not None)
            or (divergent>0 and (type(first) is not int or not 1<=first<=512))
            or (name=="complete.json")!=(divergent==0 and auxiliary==0)):
        raise ValueError("accuracy status differs from completion artifact")
    argv_data=(root/"launch.json").read_bytes()
    client=_client(timing,batch,warm,steps)
    if native:
        client.update(start_frontier_d_ordinal=warm,end_frontier_d_ordinal=warm+steps)
    return dict(batch=batch,tp=tp,fixed_context_length=_launch_context(json.loads(argv_data)),
                launch_argv_sha256=sha256(argv_data).hexdigest(),pair_sha256=_digest(report["pair_sha256"]),
                imports=dict(rank_receipts=tp*batch,host_only_layer_rows_per_rank=host_rows),
                placement=placement,graph=graph_summary,
                client=client,
                accuracy=dict(status="performance_only" if name=="performance-complete.json" else "native_suffix_match",
                              divergent_requests=divergent,first_differing_d_ordinal=first,
                              producer_auxiliary_differences=auxiliary))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,nargs="+")
    parser.add_argument("--expected-context",type=int)
    args=parser.parse_args()
    try:
        results=[read_run(path) for path in args.runs]
        if args.expected_context is not None and any(
                row["fixed_context_length"]!=args.expected_context for row in results):
            raise ValueError("run launch context differs from the fixed sweep context")
        print(json.dumps(results,indent=2))
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
