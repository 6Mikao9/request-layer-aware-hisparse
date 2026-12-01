"""Standalone SM80 correctness and compile gate for the opaque page gather."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from benchmarks.vllm_hma_resident_null_gate import BLOCK, WIDTH, native_gather, run_case


def _compile_case(torch, op, name):
    device = torch.device("cuda:0")
    # Large enough to distinguish a functionalization clone from the tiny
    # result, with an explicit sibling alias to the padded hot backing.
    backing = torch.empty((256, BLOCK + 16, WIDTH), dtype=torch.bfloat16, device=device)
    hot = backing[:, :BLOCK]
    alias = backing.view(-1)
    host = torch.empty((4, BLOCK * WIDTH), dtype=torch.bfloat16, pin_memory=True)
    host.copy_(torch.tensor([3, 5, 7, 11], dtype=torch.bfloat16).reshape(-1, 1).expand_as(host))
    sources = torch.tensor([[0]], dtype=torch.int32, device=device)
    destinations = torch.tensor([[128 * BLOCK]], dtype=torch.int32, device=device)
    counts = torch.ones(1, dtype=torch.int32, device=device)

    def execute(host_cache, cache, reader_alias, source, destination, valid):
        op(host_cache, cache, source, destination, valid, BLOCK)
        # Return an actual independent read (not a view of pre/post data).
        return reader_alias.view(256, BLOCK + 16, WIDTH)[128:130, :BLOCK, :2] + 1

    compiled = torch.compile(execute, fullgraph=True)
    buffer_args = (host, hot, alias, sources, destinations, counts)

    def verify(result, slot, value):
        expected = torch.zeros_like(result)
        expected.fill_(1)
        expected[slot - 128].fill_(value + 1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(hot[slot], torch.full_like(hot[slot], value), rtol=0, atol=0)
        if bool(backing[:, BLOCK:].count_nonzero().item()):
            raise AssertionError("compiled gather overwrote GPU block padding")

    backing.zero_()
    verify(compiled(*buffer_args), 128, 3)
    # Same pointers, different source and destination, eliminating constant
    # output or a warmup-only mutation as explanations for the pass.
    backing.zero_()
    sources.fill_(3 * BLOCK)
    destinations.fill_(129 * BLOCK)
    verify(compiled(*buffer_args), 129, 11)
    torch.cuda.synchronize()

    backing.zero_()
    sources.fill_(2 * BLOCK)
    destinations.fill_(128 * BLOCK)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    old_ptr = backing.untyped_storage().data_ptr()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, profile_memory=True) as profile:
        result = compiled(*buffer_args)
        torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated(device) - baseline
    live_extra = torch.cuda.memory_allocated(device) - baseline
    if old_ptr != backing.untyped_storage().data_ptr():
        raise AssertionError("current backing storage pointer changed")
    verify(result, 128, 7)

    noteworthy = {}
    for event in profile.key_averages():
        if any(token in event.key.lower() for token in ("clone", "copy", "memcpy", "page_gather", "gather_compact")):
            noteworthy[event.key] = dict(count=event.count,
                                         self_device_memory_bytes=event.self_device_memory_usage)
    storage_bytes = backing.untyped_storage().nbytes()
    return dict(path=name, compiled_fullgraph=True, exact_alias_read=True, changed_plan_verified=True,
                backing_bytes=storage_bytes, result_bytes=result.numel() * result.element_size(),
                cuda_peak_extra_bytes=peak_extra, cuda_live_extra_bytes=live_extra,
                whole_backing_allocation_not_observed=peak_extra < storage_bytes,
                profiler_clone_copy_or_gather_events=noteworthy)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)

    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise RuntimeError("Expose exactly one A100 device for this gate")
    torch.cuda.set_device(0)
    importlib.import_module("vllm._C_stable_libtorch")
    from benchmarks.vllm_page_gather_op import gather

    native = torch.ops._C_cache_ops
    custom = torch.ops.hisparse_bench
    # When the native extension only registers CUDA, give this diagnostic
    # the same no-output fake contract as the candidate. The CUDA path stays
    # the real native operator and no benchmark/service files are patched.
    native_name = "_C_cache_ops::hisparse_gather_compact"
    native_fake_added = not torch._C._dispatch_has_kernel_for_dispatch_key(native_name, "Meta")
    if native_fake_added:
        def fake(host, hot, source, destination, counts, logical_block_size):
            return None
        torch.library.register_fake(native_name, fake)

    with args.output.open("x", encoding="utf-8") as handle:
        report = dict(status="running", scope="synthetic A100 kernel and compiled alias gate",
                      native_compile_fake_added=native_fake_added, torch_version=torch.__version__,
                      cuda_build=torch.version.cuda, cases={})

        def save():
            handle.seek(0)
            json.dump(report, handle, indent=2)
            handle.write("\n")
            handle.truncate()
            handle.flush()

        def run_case_with_receipt(name, execute):
            print(f"Starting {name}", flush=True)
            report["current_case"] = name
            save()
            try:
                result = execute()
            except Exception as error:
                report.update(status="failed", error=dict(case=name, type=type(error).__name__, message=str(error)))
                save()
                raise
            report["cases"][name] = result
            report.pop("current_case")
            save()

        with torch.inference_mode():
            for name, launcher, operator in (
                ("native", native_gather, native.hisparse_gather_compact),
                ("row_parallel", gather, custom.page_gather),
            ):
                for logical in (BLOCK, 1):
                    for graph in (False, True):
                        for null in (0, BLOCK):
                            case = f"{name}/logical{logical}/{'graph' if graph else 'eager'}/null{null}"
                            run_case_with_receipt(case, lambda: run_case(
                                torch, native, logical, graph=graph, null=null, gather=launcher))
                run_case_with_receipt(f"{name}/compiler", lambda: _compile_case(torch, operator, name))
        report["status"] = "passed_correctness"
        save()


if __name__ == "__main__":
    main()
