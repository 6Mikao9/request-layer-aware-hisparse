"""Report aggregate BF16 index-key statistics from explicitly selected sealed capsules."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def index_stats(payload, rows):
    if rows < 1 or len(payload) != rows * 256:
        raise ValueError("index payload differs from expected BF16 [tokens,128] geometry")
    bits = np.frombuffer(payload, dtype="<u2").reshape(rows, 128)
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    valid = np.isfinite(values)
    finite = values[valid].astype(np.float64)
    return dict(rows=rows, finite_values=int(valid.sum()), nonfinite_values=int((~valid).sum()),
                finite_nonzero_values=int(np.count_nonzero(finite)),
                finite_absmax=float(np.abs(finite).max()) if finite.size else None,
                finite_std=float(finite.std()) if finite.size else None,
                distinct_stored_vectors=int(np.unique(bits.view(np.dtype((np.void, 256)))).size))


def audit(roots, ranks=(0, 1, 2, 3), layers=(0, 15, 30)):
    output = []
    for ordinal, root in roots:
        identity = None
        for rank in ranks:
            directory = Path(root) / f"rank-{rank}"
            receipt = json.loads((directory / "receipt.json").read_bytes())
            current = receipt["identity"]
            if (receipt["schema"] != "vllm-minimax-hma-rows-v1" or receipt["rank"] != rank
                    or current["tp"] != 4 or (identity is not None and identity != current)):
                raise ValueError(f"inconsistent sealed MiniMax TP4 identity at ordinal {ordinal}, rank {rank}")
            identity = current
            for layer in layers:
                name = f"index-{layer}"
                width, checksum = receipt["regions"][name]
                payload = (directory / name).read_bytes()
                if width != 256 or sha256(payload).hexdigest() != checksum:
                    raise ValueError(f"invalid sealed index region at ordinal {ordinal}, rank {rank}, layer {layer}")
                output.append(dict(ordinal=ordinal, rank=rank, layer=layer,
                                   **index_stats(payload, identity["prompt_tokens"])))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", metavar=("ORDINAL", "ROOT"), nargs=2, action="append", required=True)
    args = parser.parse_args()
    roots = [(int(ordinal), Path(root)) for ordinal, root in args.capture]
    if sorted(ordinal for ordinal, _ in roots) != [0, 1, 2, 15, 30]:
        parser.error("supply --capture for each of the zero-based cohort ordinals 0, 1, 2, 15, 30")
    if len({root.resolve() for _, root in roots}) != len(roots):
        parser.error("capture roots must be distinct")
    print(json.dumps(audit(roots), allow_nan=False))


if __name__ == "__main__":
    main()
