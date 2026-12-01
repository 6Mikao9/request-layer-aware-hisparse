"""Private-process-only patch enabling the r29 native host-import admission for the SSD connector."""
import hashlib
from functools import wraps
import json
import os
from pathlib import Path

PIN = "22269886a69a1d2265d624f1c7907a646398efb546b942d9032172d0ec9700a6"
MANAGER_PIN = "58296c2e58569438f0e021d371826fc367aa893d1a2e852ad185aa859f7c6e48"


def pin_auto_allocator(source):
    if hashlib.sha256(Path(source).read_bytes()).hexdigest()!=MANAGER_PIN:
        raise ValueError("wrong r29 native allocator source for automatic SSD import")


def allocate_wave_slots(manager, request, async_load, *args, **kwargs):
    if not async_load or not getattr(request,"_ssd_wave_auto_import",False):
        return manager.allocate_slots(request,*args,**kwargs)
    coordinator=manager.hisparse_coordinator
    restore=coordinator.__dict__.get("reclaim_resident_blocks")
    original=coordinator.reclaim_resident_blocks

    def guard(pool_id, shortage):
        if pool_id==coordinator.block_pool_id and shortage>0:
            raise ValueError("automatic SSD wave would reclaim an unverified resident allocation during import")
        return original(pool_id,shortage)

    coordinator.reclaim_resident_blocks=guard
    try:
        allocated=manager.allocate_slots(request,*args,**kwargs)
        if allocated is None:
            raise ValueError("automatic SSD cohort does not fit native import admission")
        return allocated
    finally:
        if restore is None:
            del coordinator.reclaim_resident_blocks
        else:
            coordinator.reclaim_resident_blocks=restore


def install_staged_scheduler_class(scheduler_cls,source_file):
    wave_path=Path(os.environ["VLLM_HMA_SSD_WAVE"])
    wave=json.loads(wave_path.read_bytes())
    modes={entry.get("staged_admission",False) for entry in wave}
    if modes=={False} or not wave:
        return
    if modes!={True} or any(entry.get("tp")!=4 or entry.get("import_placement")!="auto" for entry in wave):
        raise ValueError("staged intake requires one native TP4 automatic SSD cohort")
    from benchmarks.vllm_hma_admission_boundary import install_scheduler_hooks
    initialize=scheduler_cls.__init__
    out=Path(os.environ["VLLM_HMA_SSD_D_OUT"])/"staged-admission.jsonl"
    lengths={entry["sha"]:entry["length"] for entry in wave}
    native_dispatch=all(entry.get("native_dispatch",False) for entry in wave)
    if len(lengths)!=len(wave):
        raise ValueError("duplicate staged SSD input")
    source_root=Path(source_file).resolve().parents[2]

    @wraps(initialize)
    def staged_init(self,*args,**kwargs):
        initialize(self,*args,**kwargs)
        with out.open("x"):
            pass
        rows=[]

        def flush():
            if rows:
                with out.open("a",encoding="utf-8") as handle:
                    handle.writelines(json.dumps(row,separators=(",",":"))+"\n" for row in rows)
                rows.clear()

        def emit(row):
            rows.append(row)
            if not native_dispatch and (row["event"]=="admission_stalled" or row.get("before_decode_ordinal")==1):
                flush()

        boundary=install_scheduler_hooks(self,lengths,source_root,emit=emit,
                                         debug_terminal_admission=os.environ.get("VLLM_HMA_TERMINAL_ADMISSION_DEBUG")=="1")
        schedule,update=self.schedule,self.update_from_output

        @wraps(schedule)
        def flush_failed_schedule(*args,**kwargs):
            try:
                return schedule(*args,**kwargs)
            except Exception:
                flush()
                raise

        @wraps(update)
        def flush_finished_output(*args,**kwargs):
            try:
                result=update(*args,**kwargs)
            except Exception:
                flush()
                raise
            if boundary.admitted and not (boundary.admitted.keys() & self.requests.keys()):
                for row in rows:
                    if row["event"]=="trace_complete":
                        row["after_native_output"]=dict(
                            requests_remaining=0,
                            pending_native_work=self.kv_cache_manager.hisparse_coordinator.has_pending_work())
                flush()
            return result

        self.schedule=flush_failed_schedule
        self.update_from_output=flush_finished_output

    scheduler_cls.__init__=staged_init


def patch_source(raw):
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError("wrong r29 scheduler source")
    old=b'in ("NixlConnector", "NixlPullConnector")'
    anchor=b"allow_hisparse_host_import=("
    start=raw.index(anchor)
    end=raw.index(b"),",start)
    segment=raw[start:end]
    if segment.count(old)!=1:
        raise ValueError("changed r29 host-import capability guard")
    patched=raw[:start]+segment.replace(old,b'in ("NixlConnector", "NixlPullConnector", "MiniMaxSSDWaveConnector")')+raw[end:]
    call=(b"new_blocks = self.kv_cache_manager.allocate_slots(\n"
          b"                    request,\n"
          b"                    num_new_tokens,\n"
          b"                    num_new_computed_tokens=num_new_local_computed_tokens,")
    if patched.count(call)!=1:
        raise ValueError("changed r29 asynchronous import allocation anchor")
    patched=patched.replace(call,call.replace(
        b"self.kv_cache_manager.allocate_slots(\n                    request,",
        b"_ssd_allocate_wave_slots(\n                    self.kv_cache_manager, request, load_kv_async,"))
    return patched+b"""
from benchmarks.vllm_hma_wave_overlay import (
    allocate_wave_slots as _ssd_allocate_wave_slots,
    install_staged_scheduler_class as _ssd_install_staged_scheduler_class,
)
_ssd_install_staged_scheduler_class(Scheduler, __file__)
"""
