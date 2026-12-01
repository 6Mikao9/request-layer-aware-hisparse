"""Opt-in allocator and model storage measurements at startup boundaries."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _class_name(value):
    if value is None:
        return None
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _category(name):
    parts = name.split(".")
    if any(part in parts for part in ("vision_tower", "visual", "multi_modal_projector", "patch_merge_mlp")):
        return "vision"
    if "shared_experts" in parts:
        return "shared_experts"
    if any(part in parts for part in ("experts", "routed_experts")):
        return "routed_experts"
    if any(part in parts for part in ("embed_tokens", "lm_head")):
        return "embedding_head"
    if any(part.endswith(("_proj", "_projection")) for part in parts):
        return "projection"
    return "other"


def _storage_summary(model, device):
    modules = dict(model.named_modules(remove_duplicate=False))
    storages = {}
    sources = (
        ("parameter", model.named_parameters(remove_duplicate=False)),
        ("buffer", model.named_buffers(remove_duplicate=False)),
    )
    for kind, tensors in sources:
        for name, tensor in tensors:
            if tensor.device.type != "cuda" or tensor.device.index != device:
                continue
            storage = tensor.untyped_storage()
            size = storage.nbytes()
            if size == 0:
                continue
            key = (storage.data_ptr(), size)
            owner = modules[name.rpartition(".")[0]]
            method = getattr(owner, "quant_method", getattr(owner, "_qm", None))
            kernel = getattr(method, "kernel", None)
            if kernel is None:
                kernel = getattr(method, "moe_kernel", None)
            category = _category(name)
            entry = {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "kind": kind,
                "category": category,
                "module_class": _class_name(owner),
                "quant_method_class": _class_name(method),
                "kernel_class": _class_name(kernel),
            }
            # Attribute an alias to a recognized category, preferring parameters
            # and then stable names. Each backing allocation contributes once.
            priority = (category == "other", kind == "buffer", name)
            existing = storages.get(key)
            if existing is None:
                storages[key] = (priority, entry, 1)
            else:
                old_priority, old_entry, count = existing
                if old_priority <= priority:
                    priority, entry = old_priority, old_entry
                storages[key] = (priority, entry, count + 1)

    groups = {}
    fields = ("category", "dtype", "kind", "module_class", "quant_method_class", "kernel_class")
    for (_, size), (_, entry, aliases) in storages.items():
        key = tuple(entry[field] for field in fields)
        group = groups.setdefault(key, {
            **dict(zip(fields, key)),
            "bytes": 0,
            "storages": 0,
            "tensor_references": 0,
            "example_name": entry["name"],
            "example_shape": entry["shape"],
        })
        group["bytes"] += size
        group["storages"] += 1
        group["tensor_references"] += aliases
    return {
        "model_class": _class_name(model),
        "unique_registered_cuda_storage_bytes": sum(size for _, size in storages),
        "groups": sorted(groups.values(), key=lambda group: (-group["bytes"], group["example_name"])),
    }


def memory_snapshot(stage, model=None, output_dir=None):
    """Append one per-process audit row when HISPARSE_MEMORY_AUDIT_DIR is set.

    Call from the rank's worker thread after device selection. Scope is the
    current device and registered parameters/buffers, including storage padding.
    The hook does not synchronize, empty caches, or read tensor contents.
    """
    enabled = os.environ.get("HISPARSE_MEMORY_AUDIT_DIR")
    if not enabled:
        return None

    import torch

    row = {
        "stage": stage,
        "pid": os.getpid(),
        "cuda_initialized": torch.cuda.is_initialized(),
        "device": None,
    }
    if row["cuda_initialized"]:
        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        row.update(
            device=device,
            free_bytes=free,
            total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated(device),
            reserved_bytes=torch.cuda.memory_reserved(device),
        )
        if model is not None:
            row.update(_storage_summary(model, device))

    target = Path(output_dir if output_dir is not None else enabled)
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = target / f"model-storage-{row['pid']}.jsonl"
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row
