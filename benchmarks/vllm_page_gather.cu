// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Byte copy and physical row addressing follow the native compact gather:
// neuralmagic/vllm e8ef1e07bd2f174bebfe34c3a3e35e952931efb1,
// csrc/libtorch_stable/hisparse_kernels.cu. This experiment expands a selected
// MiniMax block into independently warp-copyable rows; it does not change the
// residency resolver, selected blocks, hot allocation, or LRU replacement.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__device__ __forceinline__ char* row_ptr(char* p, int64_t row,
                                       int rows_per_block, int64_t stride,
                                       int64_t bytes) {
  return p + (row / rows_per_block) * stride + (row % rows_per_block) * bytes;
}

__device__ __forceinline__ void copy_row(int lane, const char* src, char* dst,
                                       int64_t bytes) {
  const auto alignment = reinterpret_cast<uintptr_t>(src) |
                         reinterpret_cast<uintptr_t>(dst) | bytes;
  if (!(alignment & 15)) {
    for (int64_t j = lane; j < bytes / 16; j += 32)
      __stcg(reinterpret_cast<uint4*>(dst) + j,
             __ldcg(reinterpret_cast<const uint4*>(src) + j));
  } else {
    for (int64_t j = lane; j < bytes; j += 32)
      __stcg(dst + j, __ldcg(src + j));
  }
}

__global__ void gather_rows(char* host, char* hot, const int32_t* sources,
                            const int32_t* destinations, const int32_t* counts,
                            int top_k, int logical_rows, int host_block_rows,
                            int hot_block_rows, int64_t host_rows,
                            int64_t hot_rows, int64_t host_stride,
                            int64_t hot_stride, int64_t row_bytes) {
  const int request = blockIdx.x;
  const int warps = blockDim.x / 32;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int count = min(max(counts[request], 0), top_k);
  const int64_t plan_base = static_cast<int64_t>(request) * top_k;
  // Keep the native grid budget; parallelize rows rather than whole pages.
  for (int item = blockIdx.y * warps + warp; item < count * logical_rows;
       item += gridDim.y * warps) {
    const int col = item / logical_rows;
    const int offset = item % logical_rows;
    const int32_t source = sources[plan_base + col];
    const int32_t destination = destinations[plan_base + col];
    if (source < 0 || destination < 0 || destination >= hot_rows) continue;
    char* dst = row_ptr(hot, static_cast<int64_t>(destination) + offset,
                        hot_block_rows, hot_stride, row_bytes);
    if (static_cast<int64_t>(source) + logical_rows <= host_rows) {
      const char* src = row_ptr(host, static_cast<int64_t>(source) + offset,
                                host_block_rows, host_stride, row_bytes);
      copy_row(lane, src, dst, row_bytes);
    } else {
      for (int64_t j = lane; j < row_bytes; j += 32) __stcg(dst + j, char(0));
    }
  }
}
}

extern "C" int hisparse_page_gather(
    void* host, void* hot, const int32_t* sources, const int32_t* destinations,
    const int32_t* counts, int batch, int top_k, int logical_rows,
    int host_block_rows, int hot_block_rows, int64_t host_rows, int64_t hot_rows,
    int64_t host_stride, int64_t hot_stride, int64_t row_bytes, void* stream) {
  if (batch <= 0 || top_k <= 0) return int(cudaSuccess);
  int chunks = 64 / batch;
  chunks = chunks < 1 ? 1 : (chunks > 8 ? 8 : chunks);
  gather_rows<<<dim3(batch, chunks), 512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<char*>(host), static_cast<char*>(hot), sources, destinations,
      counts, top_k, logical_rows, host_block_rows, hot_block_rows, host_rows,
      hot_rows, host_stride, hot_stride, row_bytes);
  return int(cudaGetLastError());
}
