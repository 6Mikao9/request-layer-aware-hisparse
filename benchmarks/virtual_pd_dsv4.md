# DeepSeek-V4-Flash sequential file PD

Use SGLang e7399a46f420d5903c3f2eddee74f0f9cfe68e11, a local SSD directory with hard-link support, a fixed checkpoint revision and matching TP on both sides. Set MODEL_PATH, MODEL_REVISION and HANDOFF to deployment-specific paths/identity. SGLANG_PACKAGE is the package directory containing srt/. The runtime checks eight source digests before installing the scheduler callbacks.

```bash
python -m benchmarks.virtual_pd_dsa_server --codec dsv4 --role prefill --preflight-source "$SGLANG_PACKAGE" --root "$HANDOFF" --revision "$MODEL_REVISION" -- --tp-size 8
python -m pytest -q runtime/test_virtual_pd_dsv4.py runtime/test_virtual_pd_dsv4_state.py runtime/test_virtual_pd_dsa.py
python -m benchmarks.virtual_pd_dsa_server --codec dsv4 --role prefill --root "$HANDOFF" --revision "$MODEL_REVISION" -- --model-path "$MODEL_PATH" --tp-size 8 --port 30000
```

Submit each request to POST /generate with explicit rid, input_ids, bootstrap_host "2.2.2.2", unique integer bootstrap_room and deterministic sampling_params. Use a fresh directory per capture. Wait for every request to finish and for its per-rank shard manifest. Stop the producer and wait for all its workers to exit. Start the receiver and submit the identical JSON requests.

```bash
python -m benchmarks.virtual_pd_dsa_server --codec dsv4 --role decode --root "$HANDOFF" --revision "$MODEL_REVISION" -- --model-path "$MODEL_PATH" --tp-size 8 --port 30000 --hisparse-config "$HISPARSE_CONFIG"
```

Supply the host capacity and hot-buffer configuration for the deployment in HISPARSE_CONFIG. For a fully resident receiver pass --resident-decode before the standalone -- and omit --hisparse-config. Compare output token IDs against a separately generated ordinary greedy reference before timing. GPU correctness, graph replay and performance require actual worker evidence.

The ordinary paged CUDA Flash layout supports SWA, C4 and C128 KV, registered packed or split index K/scale regions, SWA-mapped rolling states and request-scoped compressor state. A HiSparse receiver writes C4 history into preallocated host pages while keeping indices, C128, SWA and compressor state on device. Each rank verifies shard identity, SHA-256 and destination contents before the native admission callback consumes the saved first token. The native page ABI transfers full physical pages, including padding. Use private SSD permissions since the artifacts contain model state and can include padding bytes. Restore errors are fatal to the wave. Peak producer CPU memory includes one full rank shard per active exporter. The current implementation requires resident prefill, DP/PP/DCP=1 and matched stage, topology and layouts. Unified KV, uniform-FP8 split rope, request-window SWA, speculative decoding and V4.1 low ratios are outside its coverage.

## Steady and smooth same-level arms

Start from the deployed model config. The arm builder checks the eviction groups against the checkpoint's actual C4 layer IDs. It lists every C4 resident/hot layer and every C128 layer. Level 2 uses the first two groups from the measured C4 eviction order. Choose a level intentionally. For a fixed-level control use --fixed. For a pressure-driven run omit --fixed on both arms.

```bash
export HISPARSE_CONFIG='{"top_k":512,"device_buffer_size":1024,"host_to_device_ratio":4}'
for mode in steady smooth; do
  python -m benchmarks.dsv4_pd_arm --model-config "$MODEL_PATH/config.json" --mode "$mode" --level 2 --fixed --out "$HANDOFF/$mode.json" > "$HANDOFF/$mode-plan.json" || exit 1
  python -m benchmarks.virtual_pd_dsa_server --codec dsv4 --role decode --preflight-source "$SGLANG_PACKAGE" --root "$HANDOFF" --revision "$MODEL_REVISION" --overlap --hisparse-elastic-config "$HANDOFF/$mode.json" -- --tp-size 8 --hisparse-config "$HISPARSE_CONFIG" || exit 1
done
```

Start one decoder at a time, setting MODE to steady or smooth. Keep the same measured request wave and native full-graph batch buckets on both arms. The example assumes GRAPH_CONFIG contains the deployed SGLang JSON with prefill.backend disabled, decode.backend full and measured batch sizes.

```bash
python -m benchmarks.virtual_pd_dsa_server --codec dsv4 --role decode --root "$HANDOFF" --revision "$MODEL_REVISION" --overlap --hisparse-elastic-config "$HANDOFF/$MODE.json" -- --model-path "$MODEL_PATH" --port 30000 --tp-size 8 --hisparse-config "$HISPARSE_CONFIG" --cuda-graph-config "$GRAPH_CONFIG"
```

On native direct admission both arms receive C4 in host pages; the PR fills the resident logical rows selected by the initial level before decode. Steady keys its graph by shape and level. Smooth traces its route-table selection in one graph set. The pinned C4 swap routine optionally emits miss counts. For a separate miss-rate diagnostic the denominator is the original valid C4 selections from the indexer on actual requests, and the numerator is the native swap kernel's actual H2D miss plan after any smooth masks. Exclude padded graph lanes, SWA and C128 from this metric. Record native graph replay, actual batch and zero prefill overlap together with complete greedy suffix equality. The config builder reports intended modes only. Its output alone cannot establish an actual replay, a realized miss rate or a latency.

For the diagnostic restart the same B, D or E decoder with the additional launcher option `--c4-misses "$HANDOFF/misses-$MODE"` before the standalone --. Use a new directory for each run. Each rank emits one JSON line per actual scheduler decode batch, with [original selected records, native H2D miss records] per C4 pool layer in model order. The base C4 stock kernel receives its real optional miss-plan tensors and still performs I/O. The probe synchronizes before and after every batch; use only the clean process for TPOT. Sum counts over matched steps within a rank and divide total missed by total selected. Rank-local replicas should be checked before aggregating. An all-zero denominator has no defined rate. graph_eligible is the native result field when available; collect graph replay evidence separately.
