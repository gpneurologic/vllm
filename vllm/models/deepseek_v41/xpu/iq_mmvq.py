# SPDX-License-Identifier: Apache-2.0
"""ctypes binding for _ds41_iq_mmvq.so (csrc/xpu/ds41_iq_mmvq.cpp): llama.cpp-style
decode GEMV for IQ1_M / IQ2_XXS / IQ2_XS experts with q8_1 activations.

Build: tools/build_ds41_iq_mmvq.sh (oneAPI icpx). The library is looked for
next to this module, or at VLLM_DS41_IQ_LIB. Kernels run on the current torch
XPU stream's sycl::queue, so they work under graph capture."""
from __future__ import annotations

import ctypes
import os

import torch

_ERR = 256
_lib = None
Q8_BLOCK_BYTES = 36  # half d, half s, int8 qs[32]


def _path() -> str:
    return os.environ.get("VLLM_DS41_IQ_LIB") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "_ds41_iq_mmvq.so")


def available() -> bool:
    return os.path.exists(_path())


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(_path())
        vp, i, i64, cp = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_char_p
        L.ds41_q8_1_quantize.argtypes = [vp, vp, i, vp, i, i, cp, i]
        L.ds41_q8_1_quantize.restype = i
        L.ds41_moe_mmvq.argtypes = [vp, i, vp, i64, i64, vp, i, i, vp, i, vp, i, i, i, cp, i]
        L.ds41_moe_mmvq.restype = i
        if hasattr(L, "ds41_moe_mmvq_grouped"):
            L.ds41_moe_mmvq_grouped.argtypes = L.ds41_moe_mmvq.argtypes
            L.ds41_moe_mmvq_grouped.restype = i
        if hasattr(L, "ds41_moe_mmvq2"):
            L.ds41_moe_mmvq2.argtypes = [vp, i, vp, i64, i64, vp, i, i, vp, i, vp, i, i, i, i, i,
                                         cp, i]
            L.ds41_moe_mmvq2.restype = i
        _lib = L
    return _lib


def _queue(t: torch.Tensor) -> int:
    return torch.xpu.current_stream(t.device).sycl_queue


def quantize_q8_1(x: torch.Tensor) -> torch.Tensor:
    """x [R, K] bf16/fp32 contiguous -> uint8 [R, K/32 * 36] q8_1 blocks."""
    R, K = x.shape
    assert x.is_contiguous() and K % 32 == 0 and x.dtype in (torch.bfloat16, torch.float32)
    out = torch.empty(R, K // 32 * Q8_BLOCK_BYTES, dtype=torch.uint8, device=x.device)
    err = ctypes.create_string_buffer(_ERR)
    rc = lib().ds41_q8_1_quantize(_queue(x), x.data_ptr(), int(x.dtype == torch.bfloat16),
                                  out.data_ptr(), R, K, err, _ERR)
    if rc:
        raise RuntimeError(f"ds41_q8_1_quantize: {err.value.decode()}")
    return out


def has_grouped() -> bool:
    return available() and hasattr(lib(), "ds41_moe_mmvq_grouped")


def has_rows() -> bool:
    return available() and hasattr(lib(), "ds41_moe_mmvq2")


def moe_mmvq(xq: torch.Tensor, K: int, w: torch.Tensor, qtype: int, idx_flat: torch.Tensor,
             e_start: int, n_local: int, xdiv: int, grouped: bool = False) -> torch.Tensor:
    """y [P, N] float32: row p = W[idx[p] - e_start] @ x[p // xdiv] for local experts,
    zeros otherwise. w [E, N, row_bytes] uint8; idx_flat [P] int32. grouped: pairs
    routed to the same expert share one read of its weights (several tokens per
    step, e.g. speculative-decoding verification); same result."""
    E, N, rb = w.shape
    P = idx_flat.shape[0]
    assert idx_flat.dtype == torch.int32 and idx_flat.is_contiguous()
    y = torch.empty(P, N, dtype=torch.float32, device=w.device)
    err = ctypes.create_string_buffer(_ERR)
    fn = lib().ds41_moe_mmvq_grouped if grouped else lib().ds41_moe_mmvq
    rc = fn(_queue(w), qtype, w.data_ptr(), w.stride(0), rb, idx_flat.data_ptr(),
                             e_start, n_local, xq.data_ptr(), xdiv, y.data_ptr(), P, N, K,
                             err, _ERR)
    if rc:
        raise RuntimeError(f"ds41_moe_mmvq{'_grouped' if grouped else ''}: {err.value.decode()}")
    return y


def moe_mmvq2(xq: torch.Tensor, K: int, w: torch.Tensor, qtype: int, idx_flat: torch.Tensor,
              e_start: int, n_local: int, xdiv: int, rows: int = 4,
              grouped: bool = False) -> torch.Tensor:
    """moe_mmvq with `rows` output rows per sub-group (activation reads shared)."""
    E, N, rb = w.shape
    P = idx_flat.shape[0]
    assert idx_flat.dtype == torch.int32 and idx_flat.is_contiguous()
    y = torch.empty(P, N, dtype=torch.float32, device=w.device)
    err = ctypes.create_string_buffer(_ERR)
    rc = lib().ds41_moe_mmvq2(_queue(w), qtype, w.data_ptr(), w.stride(0), rb, idx_flat.data_ptr(),
                              e_start, n_local, xq.data_ptr(), xdiv, y.data_ptr(), P, N, K, rows,
                              int(grouped), err, _ERR)
    if rc:
        raise RuntimeError(f"ds41_moe_mmvq2: {err.value.decode()}")
    return y


# --- prefill helpers (ds41_iq_mmvq_has_prefill): one streamed expert at a time -----------------
_PF_ERR = ctypes.create_string_buffer(_ERR)


def has_prefill() -> bool:
    return available() and hasattr(lib(), "ds41_iq_mmvq_has_prefill")


def _pf():
    L = lib()
    if not getattr(L, "_ds41_pf", False):
        vp, i, i64, cp, f = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_char_p,
                             ctypes.c_float)
        L.ds41_dequant2_bf16.argtypes = [vp, i, vp, i, i, i64, vp, i, vp, i, i, i64, vp, cp, i]
        L.ds41_dequant2_bf16.restype = i
        L.ds41_swiglu_scale_bf16.argtypes = [vp, vp, i, i, vp, i64, f, vp, cp, i]
        L.ds41_swiglu_scale_bf16.restype = i
        L.ds41_scatter_add_rows.argtypes = [vp, vp, i, i, vp, vp, cp, i]
        L.ds41_scatter_add_rows.restype = i
        L._ds41_pf = True
    return L


def dequant2_bf16(q: int, a_ptr: int, qt_a: int, n_a: int, k_a: int, rb_a: int, dst_a: torch.Tensor,
                  b_ptr: int, qt_b: int, n_b: int, k_b: int, rb_b: int, dst_b: torch.Tensor) -> None:
    """Two GGUF matrices (device byte addresses a_ptr / b_ptr, rows rb_* bytes apart) -> bf16
    dst_a [n_a, k_a], dst_b [n_b, k_b] (contiguous). q: the stream's sycl queue (_queue)."""
    rc = _pf().ds41_dequant2_bf16(q, qt_a, a_ptr, n_a, k_a, rb_a, dst_a.data_ptr(), qt_b, b_ptr,
                                  n_b, k_b, rb_b, dst_b.data_ptr(), _PF_ERR, _ERR)
    if rc:
        raise RuntimeError(f"ds41_dequant2_bf16: {_PF_ERR.value.decode()}")


def swiglu_scale_bf16(q: int, h: torch.Tensor, w: torch.Tensor, limit: float,
                      a: torch.Tensor) -> None:
    """a [n, I] bf16 = silu(clamp(h[:, :I])) * clamp(h[:, I:]) * w[:, 0], h [n, 2I] bf16
    contiguous, w [n, 1] fp32 (any row stride)."""
    n, I2 = h.shape
    rc = _pf().ds41_swiglu_scale_bf16(q, h.data_ptr(), n, I2 // 2, w.data_ptr(), w.stride(0),
                                      float(limit or 0.0), a.data_ptr(), _PF_ERR, _ERR)
    if rc:
        raise RuntimeError(f"ds41_swiglu_scale_bf16: {_PF_ERR.value.decode()}")


def scatter_add_rows(q: int, y: torch.Tensor, rows: torch.Tensor, out: torch.Tensor) -> None:
    """out[rows[t]] += y[t].float(); y [n, H] bf16 contiguous, rows int64 distinct, out fp32."""
    n, H = y.shape
    rc = _pf().ds41_scatter_add_rows(q, y.data_ptr(), n, H, rows.data_ptr(), out.data_ptr(),
                                     _PF_ERR, _ERR)
    if rc:
        raise RuntimeError(f"ds41_scatter_add_rows: {_PF_ERR.value.decode()}")
