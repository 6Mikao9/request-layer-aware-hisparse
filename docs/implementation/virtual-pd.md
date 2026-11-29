# Sequential MiniMax capture and decode

Use the locked Linux e739 A100 image with the original checkpoint and sealed workload. RELEASE is the checkout of e2e/inspection/minimax-a100-night-20261122. Keep the sealed directory, checkout and model readable inside the image. CAPTURE is a private SSD path. A complete existing three-request producer directory is reused. An absent directory is created only in execute mode. Partial captures fail closed.

```sh
python benchmarks/virtual_pd_minimax.py --release "$RELEASE" --model /model \
  --sealed /sealed --sglang-python /opt/sglang/python --capture "$CAPTURE" \
  --out /results/b1-preflight --context 33792
```

For an allocated eight-card machine use a fresh output directory and append `--execute`. The default device list is 0 through 7. The TP4 producer uses the first four, writes main K/V, replicated index K and the boundary token, and stops its service before the TP8 runner starts. The TP8 runner checks a native baseline and three eager B1 imports. Each import remaps source rank by integer division by two and verifies 60 layers on each of eight ranks. The receiver checks eight greedy token IDs including the boundary token. This profile covers MiniMax-M3.1-Flash with the historical sealed three-request calibration workload. It does not measure continuous batching throughput or support vLLM.

The release's tp4-tp8-real-b1-20261122.json records an earlier GPU run with three inputs, 24 rank readbacks and eight matching greedy tokens per input. The wrapper itself has CPU-only validation. Changes to model revision, precision, head layout or engine require independent validation.

## GLM-5.1 DSA

The branch implements a sequential file handoff between two pinned SGLang servers with the same GLM checkpoint, tokenizer and TP topology. The prefill workers export the main MLA history, index K and scales, optional compression state and the first output token. After the producer releases the GPUs, the decode workers use native fake-PD bootstrap to allocate new host and logical slots, validate and restore each rank's shard, then admit the request through the transfer callback. CPU tests cover row relocation, a two-rank callback simulation and request or boundary-token mismatches. Real GLM-5.1 GPU continuation still needs a comparison with an uninterrupted reference. Cross-engine transfer requires a separate layout contract. See the [GLM-5.1 producer, receiver and CPU preflight instructions](../../benchmarks/virtual_pd_dsa.md).

## Separate TP4 and TP8 windows

Use the same four required arguments for either B1 capture or reuse: --release, --model, --sealed and --capture. With --phase prefill only four allocated devices are required. The producer exits after sealing the three-request workload. At a later time use --phase preflight for CPU validation, then --phase decode for TP8, with --sglang-python, --context and a fresh --out for each. Decode uses an existing capture. For a larger committed producer ledger, supply --rid RID1 RID2 RID3 to select the three calibration requests in order. Add --elastic-config runtime/fixtures/elastic/minimax_m3_steady.json to exercise the PR runtime. The B1 --decode-graph switch enables full graph capture for both comparison arms. B1 does not certify individual graph replays.

## MiniMax B8 full graph qualification

The B8 driver imports eight independent long requests from an existing unencrypted producer ledger and its rank files. Supply eight ordered IDs with --rid if the ledger contains additional committed requests. Use one split and length bucket. The receiver runs a single service for the entire cohort and issues one batched request. The sealed requests must allow at least eight output tokens. For an existing eight-request capture the commands below select the ledger order. Run from the repository root inside the pinned Linux image. Keep the checkout, companion, capture, model and sealed input mounts read-only. The output mount needs write access. The receipt probe needs importable pinned SGLang and its dependencies even in CPU mode.

```bash
common=(--release "$RELEASE" --capture "$CAPTURE8" --model /model --sealed /sealed
        --sglang-python /opt/sglang/python)
python benchmarks/virtual_pd_minimax_b8.py "${common[@]}" --out /results/b8-plan \
  --elastic-config runtime/fixtures/elastic/minimax_m3_steady.json
python benchmarks/virtual_pd_minimax_b8.py "${common[@]}" --out /results/b8-stock \
  --stock --execute
python benchmarks/virtual_pd_minimax_b8.py "${common[@]}" --out /results/b8-elastic \
  --elastic-config runtime/fixtures/elastic/minimax_m3_steady.json \
  --reference /results/b8-stock --execute
```

An existing completed stock B8 run can supply --reference. The driver checks its manifest identities, first tokens, all eight generated IDs per request and its graph receipt. Default mode runs the companion preflight and starts no service. The pinned graph archive is tp8_import_graph_b8_v1/tp8-import-graph-b8-v1.tar.gz, SHA-256 5ee673a7b9759a758570aadc44dca9de98484c62373f21e28d28fc899e44df4c. It applies the v1 file receiver to pristine e739 and instruments the full graph backend. Acceptance requires 64 rank/request readbacks, seven actual B8 dispatches per rank, the same ordered requests and sequence lengths, and 56 returned B8 replays. The stock comparison writes stock-comparison.json separately from graph qualification in complete.json. This experiment measures a short, fixed wave and provides no sustained serving throughput or SLO estimate.

### Companion distribution and CPU verification

By default the B8 wrapper leaves total KV rows to SGLang. Supply `--physical-rows` only to reproduce a previously measured allocation. The November 29 initial eight-token correctness run used the historical companion's 47,360 physical rows in both arms. Its fixed eight-token window and pool size apply only to that qualification. The separate high-pressure service driver reads the live allocator, retains natural EOS and configures full decode graph buckets through the requested batch.

Mount the e739 MiniMax companion release named minimax-a100-night-20261122 as RELEASE. The source checkout and binary archives come from the same November 22 release; this repository does not redistribute that external checkout. The complete relative paths and SHA-256 pins are in benchmarks/verify_minimax_companion.py. Keep the producer Python files extracted alongside tp4-prefill-v2d.tar.gz. The verifier compares the files with that locked archive, reconstructs the B8 receiver overlay in temporary storage, checks stock device order, and resolves the PR launcher without CUDA, sealed prompts, or model weights.

```sh
python -m benchmarks.verify_minimax_companion "$RELEASE"
```

For model-bound preflight and execution, mount the exact checkpoint and tokenizer, the sealed workload directory containing requests.jsonl and manifest.json, and the SSD capture directory containing completed.jsonl plus requests/<rid>/manifest.json and all referenced rank files. An operator with only public receipts can run the companion verification when supplied the release. Model-bound preflight also needs the private artifacts and pinned image.
