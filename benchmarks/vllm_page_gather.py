"""Experimental native-plan row-parallel gather; not installed in model runs."""
import ctypes
import os

_library = None


def preload():
    """Load before compilation/capture; the run manifest pins this exact binary."""
    global _library
    if _library is None:
        _library = ctypes.CDLL(os.environ["HISPARSE_PAGE_GATHER_LIBRARY"])
        fn = _library.hisparse_page_gather
        fn.restype = ctypes.c_int
        fn.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_int] * 5
                       + [ctypes.c_int64] * 5 + [ctypes.c_void_p])


def launch(ops, host, hot, source, destination, counts, logical_block_size):
    import torch
    preload()
    if (host.ndim != 2 or hot.ndim != 3 or source.ndim != 2
            or destination.shape != source.shape or not host.is_pinned()
            or not hot.is_cuda or hot.dtype != host.dtype or hot.device != source.device
            or hot.device != destination.device or hot.device != counts.device
            or any(t.dtype != torch.int32 or not t.is_contiguous()
                   for t in (source, destination, counts))
            or min(host.shape) <= 0 or min(hot.shape) <= 0
            or hot.stride(2) != 1 or hot.stride(1) != hot.shape[2]
            or host.stride(1) != 1 or host.stride(0) < host.shape[1]
            or logical_block_size not in (1, 128)):
        raise ValueError("unsupported experimental compact gather layout")
    row_bytes = hot.shape[-1] * hot.element_size()
    block_bytes = host.shape[1] * host.element_size()
    if block_bytes % row_bytes or counts.numel() < source.shape[0]:
        raise ValueError("inconsistent host rows or plan counts")
    host_block_rows = block_bytes // row_bytes
    with torch.cuda.device(hot.device):
        rc = _library.hisparse_page_gather(
            host.data_ptr(), hot.data_ptr(), source.data_ptr(),
            destination.data_ptr(), counts.data_ptr(), source.shape[0],
            source.shape[1], logical_block_size, host_block_rows, hot.shape[1],
            host.shape[0] * host_block_rows, hot.shape[0] * hot.shape[1],
            host.stride(0) * host.element_size(),
            hot.stride(0) * hot.element_size(), row_bytes,
            torch.cuda.current_stream(hot.device).cuda_stream)
    if rc:
        raise RuntimeError(f"experimental page gather CUDA launch failed: {rc}")
