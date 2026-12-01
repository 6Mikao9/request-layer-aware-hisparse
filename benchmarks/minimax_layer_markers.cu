#include <cuda_runtime_api.h>

// Separate symbols let CUPTI report marker roles without a CPU NVTX range
// around each module. A graph replay executes one CTA per marker.
extern "C" __global__ void mm_marker_decoder_begin() {}
extern "C" __global__ void mm_marker_attention_begin() {}
extern "C" __global__ void mm_marker_attention_end() {}
extern "C" __global__ void mm_marker_decoder_end() {}

extern "C" int mm_launch_layer_marker(int stage, cudaStream_t stream) {
  switch (stage) {
    case 0: mm_marker_decoder_begin<<<1, 1, 0, stream>>>(); break;
    case 1: mm_marker_attention_begin<<<1, 1, 0, stream>>>(); break;
    case 2: mm_marker_attention_end<<<1, 1, 0, stream>>>(); break;
    case 3: mm_marker_decoder_end<<<1, 1, 0, stream>>>(); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}
