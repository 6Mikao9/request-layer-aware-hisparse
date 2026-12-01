# MiniMax TP4 ordinary GPU cache file handoff

Use the existing hybrid wave unchanged, or choose the independent
`benchmarks.vllm_minimax_resident_pd` runner and pass `--cache-mode hybrid`.
The resident reference uses `--cache-mode resident` for both launch and run.
It preserves the MiniMax sparse attention model and the original checkpoint,
while disabling the runtime HiSparse cache. Its decoder uses the ordinary
GPU KV allocator, without a host cache or hot-slot routing.

For the resident runner, supply a JSON list containing the original HMA
layout descriptor in producer order. Each item is
`[group, [field, layer], native_layer_name, page_tokens, row_bytes, dtype, shape_after_block_axis, strides]`.
The receiver computes the exact compact JSON digest and compares it with
each original capture's runtime layout digest. The witness may come from
the original worker or an independently reconstructed identical allocation.
A digest string alone does not describe the source byte layout. There is
no need to run prefill again when the original snapshot and matching
layout witness are available.

To make the witness, call the exporter inside a matching hybrid receiver
worker after cache registration. Run it on one designated TP rank and
use a fresh private output path.

```python
from benchmarks import vllm_hma_wave_connector as hybrid
from benchmarks.vllm_minimax_resident_pd import export_source_layout

export_source_layout(hybrid.WORKER, self.caches, private_output_path,
                     sealed_producer_runtime_layout_sha256)
```

Here `self` is the hybrid worker's SSD connector after
`register_kv_caches` has assigned `self.caches`. The exporter reads
tensor metadata only and verifies the producer SHA before writing.

Launch and run use an identical cohort, B, layout witness and timing mode.

```bash
python -m benchmarks.vllm_minimax_resident_pd --cache-mode resident launch \
  --model "$MODEL" --argv "$BASE_ARGV" --weights-manifest "$WEIGHTS" \
  --cohort "$COHORT" --source-layout "$SOURCE_LAYOUT" --batch 8 \
  --mode profiled --intervals 256 --out "$OUT" --execute

python -m benchmarks.vllm_minimax_resident_pd --cache-mode resident run \
  --served-model "$ALIAS" --url "$URL" --cohort "$COHORT" \
  --source-layout "$SOURCE_LAYOUT" --batch 8 --mode profiled --intervals 256 --out "$OUT"
```

The receiver checks all original TP4 rank identities before the wave.
At import it verifies ordinary BF16 shapes and strides, one KV head per
rank, 128-token pages, fresh block IDs, all 60 main and index payload
hashes, and bytes read back from the new destinations. The four ranks
must agree on the ordinary destination layout. The scheduler receives
completion only when the whole wave has passed its readback votes.
If native allocation refuses an async external-prefix request, the
resident runner reports that the fixed cohort does not fit.
The profiled run verifies actual full B and consecutive full decode
Graph replays in the timed window. Compare this with an independent
clean run of the same resident arm to validate the timing point.

Output suffix comparison is strict by default. Supply
`--allow-output-differences` to both commands for an explicitly
performance-only run when the sealed auxiliary control or the decoder's
equal-length suffix differs.

