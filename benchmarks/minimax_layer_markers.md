# MiniMax module boundaries in a profiled CUDA Graph

Build a fresh binary in the target image. Bind the private binary, its SHA‑256 and the exact MiniMax model source digest in the run receipt.

Mount the full host Nsight Systems installation read-only with `-v /opt/nvidia/nsight-systems/2025.3.2:/nsys:ro`. The CLI is `/nsys/target-linux-x64/nsys`; prepend that directory to `PATH` for the window wrapper and SQLite export.

```sh
nvcc -O3 -arch=sm_80 --cudart shared -Xcompiler -fPIC -shared \
  benchmarks/minimax_layer_markers.cu -o /private/mm-layer-markers.so
sha256sum /private/mm-layer-markers.so
export PATH="/nsys/target-linux-x64:$PATH"

python -m benchmarks.pd_nsight_window --range 3:5 --output /private/marker-gate -- \
  python -m benchmarks.minimax_layer_markers gate /private/mm-layer-markers.so BINARY_SHA256
nsys export --type sqlite --output /private/marker-gate.sqlite /private/marker-gate.nsys-rep
python -m benchmarks.minimax_layer_markers analyze /private/marker-gate.sqlite \
  --range 3:5 --tp-size 1 --batch 1 --layers 0-1 --output /private/marker-gate.json
```

Run both the miniature CUDA payload test and the SQLite analyzer before instrumenting the full model. The miniature Graph uses the same wrappers and validates the resulting tensor, but does not exercise any model module or swap kernel.

Launch the profiled twin with the existing steady arguments after the second `--`, including `--execute` and a fresh `--out`.

```sh
python -m benchmarks.pd_nsight_window --range 33:64 --output /private/model-markers -- \
  python -m benchmarks.minimax_layer_profile \
  --marker-library /private/mm-layer-markers.so --marker-binary-sha256 BINARY_SHA256 \
  -- STEADY_DECODER_ARGUMENTS
```

The wrapper adds its own startup hook to the worker's PYTHONPATH only. It runs the original `sitecustomize` before enabling marker hooks, preserving startup features such as singleton NCCL reuse. The hook wraps the exact MiniMax module before model initialization or Graph capture, and writes one startup receipt per verified distributed rank when the decoder first enters decode capture. It accepts only executed TP4 or TP8 A/B/D/E decoders and refuses concurrent teacher, miss and selection diagnostics. The source pin defaults to the frozen `e7399a46` mirror. For an approved source variant, inspect its method boundaries and pass the verified `--marker-source-sha256`. The clean command stays on `benchmarks.minimax_pd_steady`. The wrapper publishes `layer-profile/profile-complete.json` with `timing_qualified=false`. Rank startup receipts prove hook entry during capture, while the SQLite analyzer still must prove actual marker replay.

Eager warmup and prefill capture run original forwards without markers. Decode capture records four marker nodes per layer. Each actual replay executes those nodes on its graph stream. For the model SQLite analysis, use the exact range, `--layers 0-59 --tp-size 4 --batch 14` and actual fixed offloaded layer IDs. Do each fixed layer state in a separate window. Current swap validation expects exactly one recognizable native swap kernel for each declared offloaded layer. A generic smooth Graph with routing on resident layers requires a separately specified contract. Count marker overhead by comparing clean and instrumented diagnostics at the same configuration and report the boundary trace as instrumented timing.

Boundary spans are GPU execution timestamps on the module's primary stream, from entry marker end to exit marker start. They include internal gaps and any work joined before the marker on that stream. If a module has independently dispatched work that rejoins outside its boundary, identify it separately. The sparse swap interval comes from the same rank, replay and attention span. Plot by rank or keep all three lines paired to one declared rank-selection rule. Do not add layer maxima from different ranks. Miss snapshots require a separate diagnostic run to avoid perturbing these timing spans.
