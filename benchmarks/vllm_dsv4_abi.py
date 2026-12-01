"""Source-locked in-memory V4 C4 Hybrid corrections for r29 SM80 PD decode."""

import argparse
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import tempfile

FILES = {
    "vllm.v1.core.hisparse_coordinator": "v1/core/hisparse_coordinator.py",
    "vllm.v1.worker.gpu.block_table": "v1/worker/gpu/block_table.py",
    "vllm.v1.worker.gpu.attn_utils": "v1/worker/gpu/attn_utils.py",
    "vllm.models.deepseek_v4.compressor": "models/deepseek_v4/compressor.py",
    "vllm.models.deepseek_v4.nvidia.flashmla": "models/deepseek_v4/nvidia/flashmla.py",
}


RESIDENT_DIGEST = "d2fa61cd544fa44da79db37ba51e50039a55fc9cfc10a8edda8ae6e87e540d68"
FLASH = "vllm.models.deepseek_v4.nvidia.flashmla"


def resident_source(raw):
    from benchmarks.vllm_sm80_sparse_reference import patched_source

    if hashlib.sha256(raw).hexdigest() == RESIDENT_DIGEST:
        return raw.decode()
    result = patched_source("v4", raw, candidate=True)
    if hashlib.sha256(result.encode()).hexdigest() != RESIDENT_DIGEST:
        raise ValueError("unknown generated V4 SM80 consumer")
    return result


def patched(name, raw):
    from benchmarks.vllm_dsv4_pd import PINS

    path = FILES[name]
    sha = hashlib.sha256(raw).hexdigest()
    if name.endswith(".flashmla"):
        source = resident_source(raw)
    else:
        if sha != PINS[path]:
            raise ValueError("unsupported native V4 ABI " + path)
        source = raw.decode()

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("changed V4 overlay site: " + old)
        source = source.replace(old, new)

    if name.endswith("hisparse_coordinator"):
        edit(
            "        if self.resident_managers:\n            assert self.host_manager",
            "        if self.resident_managers:\n            for m in self.resident_managers:\n                m.block_size *= 4\n            assert self.host_manager",
        )
        edit(
            "    def build_row_mirrors(",
            """    def build_row_mirrors(self, requests):
        from benchmarks.vllm_dsv4_abi_ops import build_c4_mirrors
        return build_c4_mirrors(self,requests)

    def _build_native_c4_mirrors(""",
        )
    elif name.endswith("block_table"):
        edit(
            "        self.kernel_block_sizes_tensor = torch.tensor(",
            """        self.c4_slot_modes = torch.zeros(len(self.kernel_block_sizes), dtype=torch.int32, device=self.device)
        self.kernel_block_sizes_tensor = torch.tensor(""",
        )
        edit(
            "            self.slot_mapping_modes_tensor,\n            slot_mappings,",
            "            self.slot_mapping_modes_tensor,\n            self.c4_slot_modes,\n            slot_mappings,",
        )
        edit(
            "    slot_mapping_modes,  # [num_kv_cache_groups]",
            "    slot_mapping_modes,  # [num_kv_cache_groups]\n    c4_slot_modes,",
        )
        edit(
            "        block_indices = local_positions // kernel_block_size",
            """        c4_mode = tl.load(c4_slot_modes + group_id)
        state_span = tl.where(c4_mode == 2, kernel_block_size // 4, kernel_block_size)
        valid_c4 = (c4_mode == 0) | ((local_positions % 4) == 3)
        local_positions = tl.where(c4_mode != 0, local_positions // 4, local_positions)
        block_indices = local_positions // state_span""",
        )
        edit(
            "block_offsets = local_positions % kernel_block_size",
            "block_offsets = local_positions % state_span",
        )
        edit(
            "slot_ids = block_numbers * kernel_block_size + block_offsets",
            "slot_ids = tl.where(valid_c4 & ((c4_mode == 0) | (block_numbers > 0)), block_numbers * state_span + block_offsets, PAD_ID)",
        )
    elif name.endswith("attn_utils"):
        edit(
            "    resident_source_index = 0",
            """    from benchmarks.vllm_dsv4_abi_ops import configure_slot_modes
    configure_slot_modes(kv_cache_config,block_tables,forward_context)
    resident_source_index = 0""",
        )
    elif name.endswith("compressor"):
        edit(
            "        compress_norm_rope_store_fn(\n",
            """        c4_target = None
        if hisparse_cache is not None and kv_cache.dtype == torch.uint8:
            from benchmarks.vllm_dsv4_abi_ops import c4_store_scratch
            c4_target = kv_cache
            kv_cache, store_metadata.slot_mapping = c4_store_scratch(kv_cache, write_slots, num_actual)
        compress_norm_rope_store_fn(
""",
        )
        edit(
            "        if hisparse_cache is not None:\n            import os",
            """        if c4_target is not None:
            from benchmarks.vllm_dsv4_abi_ops import scatter_c4
            scatter_c4(kv_cache,write_slots,c4_target)
        if hisparse_cache is not None:
            import os""",
        )
    else:
        edit(
            "                    block_size=block_size,\n                    source_block_size=attn_metadata.block_size,",
            "                    block_size=self.hisparse_cache.view.block_size,\n                    source_block_size=self.hisparse_cache.runtime._host_block_size,",
        )
        edit(
            "                extra_rows = _dequantize_indexed_k_rows(",
            """                from benchmarks.vllm_dsv4_abi_ops import canonical_gather
                dequant = canonical_gather if self.hisparse_cache is not None else _dequantize_indexed_k_rows
                extra_rows = dequant(""",
        )
    compile(source, path, "exec")
    return source


_source_dir = None


def materialize(name, source):
    global _source_dir
    if _source_dir is None:
        _source_dir = tempfile.TemporaryDirectory(prefix="vllm-c4-abi-")
    digest = hashlib.sha256(source.encode()).hexdigest()
    path = Path(_source_dir.name) / digest / (name.rsplit(".", 1)[-1] + ".py")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(source.encode())
    return path


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        resident = os.environ.get("VLLM_DSV4_PD_ABI") == "resident-sm80"
        if fullname not in FILES or resident and fullname != FLASH:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        orig = spec.loader

        class Loader(importlib.abc.Loader):
            def create_module(self, spec):
                return orig.create_module(spec)

            def exec_module(self, module):
                raw = Path(spec.origin).read_bytes()
                source = resident_source(raw) if resident else patched(fullname, raw)
                # Triton derives JIT source and signatures via inspect. Both code
                # objects and module loaders must identify the generated bytes.
                path = materialize(fullname, source)
                loader = importlib.machinery.SourceFileLoader(fullname, str(path))
                module.__file__ = spec.origin = str(path)
                module.__loader__ = spec.loader = loader
                loader.exec_module(module)
                module._v4_pd_abi_sha256 = hashlib.sha256(source.encode()).hexdigest()

        spec.loader = Loader()
        return spec


def enabled():
    return os.environ.get("VLLM_DSV4_PD_ABI") == "c4-v1" and any(
        isinstance(h, Finder) for h in sys.meta_path
    )


def worker_evidence():
    if not enabled():
        return {}
    expected = {name for name in FILES if ".core.hisparse_coordinator" not in name}
    actual = {
        name: getattr(sys.modules.get(name), "_v4_pd_abi_sha256", None)
        for name in expected
    }
    plan = json.loads(
        (Path(os.environ["VLLM_HMA_SSD_D_OUT"]) / "c4-abi.json").read_bytes()
    )
    if any(not sha or plan.get(name) != sha for name, sha in actual.items()):
        raise ValueError("V4 live worker did not load the planned Hybrid ABI modules")
    return actual


def install():
    if os.environ.get("VLLM_DSV4_PD_ABI") in ("resident-sm80", "c4-v1"):
        sys.meta_path.insert(0, Finder())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    a = p.parse_args()
    print(
        json.dumps(
            {
                n: hashlib.sha256(
                    patched(n, (a.source / f).read_bytes()).encode()
                ).hexdigest()
                for n, f in FILES.items()
            }
        )
    )
