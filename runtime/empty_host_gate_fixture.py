"""Bounded host pages for exercising the pinned SGLang allocation method."""

from hashlib import sha256
from pathlib import Path


NATIVE_HOST_SHA = "0f94fd23d74613556ac5dbca59d8399fd3c5f6cbfc8758775bedb5fb5b8f9e01"
PAGE_ORDER = (3, 0, 7, 2, 5, 6, 1, 4)


def make_host(torch, k, v, *, page=128):
    from sglang.srt.mem_cache.pool_host import hisparse

    if sha256(Path(hisparse.__file__).read_bytes()).hexdigest() != NATIVE_HOST_SHA:
        raise ValueError("gate requires the inspected pinned native host allocation source")

    class Host(hisparse.HiSparseHostPoolMixin):
        def __init__(self):
            self.k_buffer, self.v_buffer = [k], [v]
            self.page_size = page
            self.token_stride_size = k.stride(0) * k.element_size()
            self.calls = []
            self.page_allocations = []
            self.cursor = 0

        def alloc(self, count):
            if count % page or self.cursor + count // page > len(PAGE_ORDER):
                raise AssertionError("gate host page budget exhausted or unaligned")
            pages = PAGE_ORDER[self.cursor:self.cursor + count // page]
            self.cursor += len(pages)
            self.page_allocations.extend(pages)
            return torch.tensor([p * page + offset for p in pages for offset in range(page)],
                                dtype=torch.int64, pin_memory=k.is_pinned())

        def alloc_paged_token_slots(self, table, allocated, slot, start, count):
            self.calls.append((slot, start, count))
            return super().alloc_paged_token_slots(table, allocated, slot, start, count)

    return Host()
