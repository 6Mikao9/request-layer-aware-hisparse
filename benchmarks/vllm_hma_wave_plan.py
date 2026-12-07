"""CPU model of the r29 HMA asynchronous import contract for a prospective multi-request receiver."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Destination:
    rid: str
    prompt_tokens: int
    first_token: int
    request_index: int
    host_blocks: tuple
    index_pages: tuple
    resident_pages: tuple


def plan_wave(requests, page_size, pages_per_host_block):
    """Plan canonical rows, including native resident tails. Inputs are real allocator block IDs.

    Each resident tuple describes one group's full ordered logical page table.
    Zero denotes an unallocated GPU page. Host stores are keyed by logical host block.
    """
    if (not requests or min(page_size,pages_per_host_block)<1
            or len({r.rid for r in requests})!=len(requests)
            or len({r.request_index for r in requests})!=len(requests)):
        raise ValueError("empty wave, duplicate request ID or reused request slot")
    seen=set()
    output={}
    for r in requests:
        if r.prompt_tokens<1 or r.first_token<0 or r.request_index<0 or not r.resident_pages:
            raise ValueError("invalid native request state")
        pages=(r.prompt_tokens+page_size-1)//page_size
        host_count=(pages+pages_per_host_block-1)//pages_per_host_block
        if len(r.host_blocks)!=host_count or len(r.index_pages)!=pages:
            raise ValueError("incomplete host backing or index")
        if any(len(table)!=pages for table in r.resident_pages):
            raise ValueError("incomplete resident group mapping")
        segments=[]
        for page in range(pages):
            host=r.host_blocks[page//pages_per_host_block]
            index=r.index_pages[page]
            resident=tuple(table[page] for table in r.resident_pages)
            if min(host,index)<=0 or min(resident)<0 or (page==pages-1 and min(resident)==0):
                raise ValueError("requires valid host, index, and allocated native last resident page")
            writes=[("host",host,page%pages_per_host_block),("index",index)]
            writes += [("resident",i,block) for i,block in enumerate(resident) if block]
            if any(key in seen for key in writes):
                raise ValueError("overlapping destination pages in fresh wave")
            seen.update(writes)
            segments.append(dict(logical_page=page,rows=min(page_size,r.prompt_tokens-page*page_size),
                host_block=host,host_offset=page%pages_per_host_block,index_page=index,
                resident_blocks=resident))
        output[r.rid]=segments
    return output
