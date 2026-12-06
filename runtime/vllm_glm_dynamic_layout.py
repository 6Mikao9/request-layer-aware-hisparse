"""GLM-5.3 64-token dynamic slab packing & max-Graph-bucket startup preflight."""
import math
from runtime.vllm_glm_dynamic_policy import GLM53_GROUPS, GLM53_LAYERS, GlmDynamicState

PAGE_SIZE = 64
MAIN_PAGE_BYTES = PAGE_SIZE * 1152  # 73,728 B
INDEX_PAGE_BYTES = PAGE_SIZE * 132  # 8,448 B
GROUP_LAYERS = 4
GPU_SLAB_STRIDE_BYTES = GROUP_LAYERS * MAIN_PAGE_BYTES  # 294,912 B
CANDIDATE_GPU_BUDGET_BYTES = 22764257280  # 77,190 * 294,912 B
CANDIDATE_HOST_GIB = 112


def max_graph_bucket_preflight(
    *,
    gpu_kv_bytes: int = CANDIDATE_GPU_BUDGET_BYTES,
    host_gib: float = CANDIDATE_HOST_GIB,
    max_graph_bucket: int = 16,
    max_context: int = 33280,
    total_vram_bytes: int = 80 * (1024**3),
    weights_and_activation_bytes: int = 36 * (1024**3),
    hot_tokens_per_req: int = 4096,
) -> dict:
    """Startup check verifying max Graph bucket, KV backing, host pool, and remaining VRAM headroom."""
    if gpu_kv_bytes <= 0 or host_gib <= 0 or max_graph_bucket < 1:
        raise ValueError("invalid GLM-5.3 dynamic startup preflight inputs")
    gpu_blocks = gpu_kv_bytes // GPU_SLAB_STRIDE_BYTES
    actual_backing = gpu_blocks * GPU_SLAB_STRIDE_BYTES
    remaining_vram = total_vram_bytes - weights_and_activation_bytes - actual_backing
    # Worst-case per-request hot + index blocks at max_graph_bucket + S78 vs S0:
    index_blocks_per_req = math.ceil(max_context / PAGE_SIZE)  # 21 owners consume 21 * 8448 = 177408 B <= 294912 B per block
    total_index_blocks = max_graph_bucket * index_blocks_per_req
    hot_blocks_per_group_req = hot_tokens_per_req // PAGE_SIZE
    # Under S57/S78, 21 logical groups need hot blocks -> wait: packed 4 layers/group = 20 groups
    packed_groups = math.ceil(GLM53_LAYERS / GROUP_LAYERS)
    total_hot_blocks = max_graph_bucket * packed_groups * hot_blocks_per_group_req
    host_page_bytes = GLM53_LAYERS * MAIN_PAGE_BYTES
    host_pages_total = int(host_gib * (1024**3)) // host_page_bytes
    host_pages_needed = max_graph_bucket * math.ceil(max_context / PAGE_SIZE)
    fits = (
        remaining_vram >= 4 * (1024**3)
        and total_index_blocks + total_hot_blocks < gpu_blocks
        and host_pages_needed <= host_pages_total
    )
    return dict(
        schema="glm53-dynamic-preflight-v1",
        page_size=PAGE_SIZE,
        gpu_slab_stride_bytes=GPU_SLAB_STRIDE_BYTES,
        gpu_blocks=gpu_blocks,
        actual_gpu_backing_bytes=actual_backing,
        remaining_vram_bytes=remaining_vram,
        max_graph_bucket=max_graph_bucket,
        max_context=max_context,
        index_blocks_worst_case=total_index_blocks,
        hot_blocks_worst_case=total_hot_blocks,
        host_pages_available=host_pages_total,
        host_pages_needed=host_pages_needed,
        feasible=fits,
    )
