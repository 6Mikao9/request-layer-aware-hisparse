"""Fixed-address K-only MiniMax index buffers in the elastic main chunk pool."""

from . import elastic_memory as em

FILE_HANDOFFS = ("b8-overlap-tp4", "b8-overlap-tp8")


def index_spec(layer, row_bytes, page):
    return em.BufferSpec(f"index_k{layer}", row_bytes, em.ALWAYS, layer=layer,
                         pad_rows=page, shape=(1, 128), dtype="bfloat16")


def validate_layout(args, layers, memory_mod, torch):
    local_dense = set(range(args["start_layer"], args["end_layer"])).intersection(args["dense_layer_ids"])
    expected_k_only = set(args["disable_value_sparse_layer_ids"] or ())
    if (not layers or local_dense or not set(layers) <= expected_k_only
            or args["index_k_pool_cls"] is not memory_mod.MHATokenToKOnlyPool
            or args["index_kv_pool_cls"] is not memory_mod.MHATokenToKVPool
            or args["dtype"] != torch.bfloat16 or args["index_dtype"] not in (None, torch.bfloat16)
            or args["idx_head_dim"] != 128 or args["head_dim"] != 128 or args["head_num"] != 1
            or args["page_size"] != 128 or args["enable_memory_saver"]):
        raise ValueError("MiniMax index_vmm requires a BF16 single-head K-only index, 128-row pages and no dense or memory-saver pool")


def pool_class(memory_mod, factory, torch):
    """Retain pinned K-only methods, substituting only its inline allocation."""
    class ElasticIndexKPool(memory_mod.MHATokenToKOnlyPool):
        def __init__(self, size, page_size, dtype, head_num, head_dim, layer_num,
                     device, enable_memory_saver, start_layer=None, end_layer=None):
            layout = factory.memory.layout
            if (size != layout.max_tokens or page_size != layout.page or dtype != torch.bfloat16
                    or (head_num, head_dim, layer_num) != (1, 128, len(factory.layers))
                    or enable_memory_saver or start_layer not in (None, 0) or end_layer is not None
                    or factory.index_stock_bytes):
                raise ValueError("unexpected MiniMax index_vmm pool constructor")
            # The native K-only subclass allocates its tensors in __init__,
            # with no overridable allocator. Initialize its immediate base.
            memory_mod.KVCache.__init__(self, size, page_size, dtype, layer_num, device,
                                        enable_memory_saver, start_layer, end_layer)
            if self.enable_custom_mem_pool or self.store_dtype != dtype:
                raise ValueError("MiniMax index_vmm does not support a custom pool or cast storage")
            self.head_num, self.head_dim = head_num, head_dim
            self.k_buffer = []
            row_bytes = head_dim * dtype.itemsize
            for layer in factory.layers:
                spec = index_spec(layer, row_bytes, page_size)
                factory.memory.add(spec)
                self.k_buffer.append(factory.memory.view(spec.name))
            factory.index_stock_bytes = layer_num * (size + page_size) * row_bytes
            factory.stock_bytes += factory.index_stock_bytes
            self._finalize_allocation_log(size)

    return ElasticIndexKPool


def validate_import_rows(runtime, index_rows):
    """Validate the active VMM index prefix before the file receiver writes it."""
    if runtime is None:
        raise RuntimeError("MiniMax index_vmm file restore requires the bound runtime")
    layout, torch = runtime.memory.layout, runtime.memory.torch
    rows = index_rows.detach().cpu()
    if rows.ndim != 1 or not rows.numel() or rows.dtype not in (torch.int32, torch.int64):
        raise ValueError("MiniMax index_vmm requires nonempty one-dimensional integer import rows")
    low, high = int(rows.min()), int(rows.max())
    if low < layout.page or high >= runtime.logical.tokens() + layout.page:
        raise ValueError("MiniMax index_vmm import rows exceed the active logical allocation")
    specs = [spec for spec in layout.specs if spec.kind == em.ALWAYS]
    if not specs:
        raise RuntimeError("MiniMax index_vmm file restore has no index buffers")
    for spec in specs:
        buffer = runtime.memory.buffers[spec.name]
        # The index always maps a contiguous prefix; check through the last row.
        end_chunk = high * spec.row_bytes // layout.chunk + 1
        if end_chunk > len(buffer.chunks) or None in buffer.chunks[:end_chunk]:
            raise RuntimeError("MiniMax index_vmm import rows lack physical backing")
