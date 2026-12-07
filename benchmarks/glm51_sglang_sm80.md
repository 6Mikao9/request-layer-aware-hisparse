# GLM-5.1 TP8 SGLang on A100

Use the frozen SGLang source e7399a46f420d5903c3f2eddee74f0f9cfe68e11 and the checkpoint revision below. Set PRIVATE to a fresh private directory on local storage with enough space for every request and eight rank shards. Set MODEL_PATH to the complete checkpoint and SGLANG_PACKAGE to the installed package directory containing srt. Set REQUESTS to the private held-out JSONL recoded with this checkpoint tokenizer. Run from the repository root.

~~~bash
set -eu
umask 077
mkdir -p "$PRIVATE"
K="$PRIVATE/kernels"; W="$PRIVATE/wave.json"; H="$PRIVATE/handoff"
REV=4665456d640bdad1661ac3123c976ca71db7c800
tool() { python -m benchmarks.glm51_pd_wave "$@"; }
tool prepare-sm80 --out "$K"
python -m benchmarks.glm51_sm80_gate --device cpu
tool freeze --requests "$REQUESTS" --wave "$W" --revision "$REV" --batch 8 --min 8192 --max-exclusive 12288
tool policy --out "$PRIVATE/policies" --level 0
HS='{"top_k":2048,"device_buffer_size":4096}'
server() {
    local role="$1"; shift
    local opts=() args=()
    case "$role" in A|B|D|E) opts+=(--receipts "$PRIVATE/receipts-$role");; esac
    case "$role" in D|E) opts+=(--elastic-config "$PRIVATE/policies/$role.json");; esac
    case "$role" in B|D|E) args+=(--hisparse-config "$HS");; esac
    tool launch --role "$role" --wave "$W" --root "$H" --model "$MODEL_PATH" --sm80-kernels "$K" --preflight-source "$SGLANG_PACKAGE" "${opts[@]}" "$@" -- "${args[@]}"
}
client() {
    local role="$1" opts=()
    case "$role" in A|B|D|E) opts+=(--reference "$PRIVATE/ref.json" --receipts "$PRIVATE/receipts-$role");; esac
    tool send --role "$role" --wave "$W" --root "$H" --out "$PRIVATE/$role.json" "${opts[@]}"
}
for role in ref P A B D E; do server "$role"; done
~~~

On the allocated A100, run the numerical gate once with the same environment and kernels. It compares the paged and ragged index logits, sparse MLA and quantization against independent Torch calculations, and replays a graph after changing indices and page mappings.

~~~bash
python -m benchmarks.glm51_sm80_gate --device cuda --kernels "$K"
~~~

Save the shell functions and variables above in both shells. Start one role at a time, wait for the server to become ready, run its client, then stop the server before starting the next role. For example, run `server ref --execute` in the first shell and `client ref` in the second. Repeat in this order with the same wave and handoff directory.

| First shell | Second shell |
|---|---|
| server ref --execute | client ref |
| server P --execute | client P |
| server A --execute | client A |
| server B --execute | client B |
| server D --execute | client D |
| server E --execute | client E |

A restores history directly into native resident device rows. B restores native HiSparse host history and the device index. D and E use the same HiSparse setup and matched steady/smooth policy templates. The default layer order is the fixture order. A fixed-level ablation adds `--fixed` to the policy command. Each decoder requires a fresh receipt directory. After 32 warm steps the default timing window covers 256 actual decode forwards with the exact wave B, native overlap and full CUDA graph. Each rank records elapsed CUDA and host time. The client verifies the P boundary token and all 512 subsequent greedy tokens against the independent resident continuation. Input/output IDs, source identifiers and artifacts belong in private storage. Import verification reads restored MLA and index bytes before admitting the request. Memory-mapped rank files reduce eager CPU allocations during restore.

The local gate covered CPU data layout, source hashes, launch planning and worker tests. A100 Triton compilation, checkpoint loading, full TP8 capture, cross-arm numerical agreement and throughput require the hardware commands above. A failed check leaves the arm unqualified.
