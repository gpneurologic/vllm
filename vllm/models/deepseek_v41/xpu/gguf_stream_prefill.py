# SPDX-License-Identifier: Apache-2.0
"""Prefill (many tokens) for streamed GGUF experts: grouped GEMMs over a batch of experts.

The per-expert prefill (gguf_stream_moe.run_expert_gguf) dequantizes each expert to bf16
and runs two torch matmuls plus ~10 small kernels, for ~128 experts per layer and card.
Here a batch of experts (all the hits of a layer, or the misses that landed together) runs
as one grouped GEMM per projection, as the GGUF model's prefill does (gguf_moe_prefill):
pairs (token, expert) sorted by expert and padded to BLOCK_M rows, weights decoded in
registers and multiplied on the XMX units. Differences: experts live in pool slots or P2P
staging buffers at arbitrary rows, so the kernels take a slot map (batch expert -> row of
the source buffer), and the down projection is Q2_K (bf16 decode, ggml dequantize_row_q2_K).
Gate/up (IQ2_XXS) uses the int8 kernel (int8 activations per 32 values, as llama.cpp MMQ).

Measured 2026-12-04 (test_pf_batch.py, 48 experts, one B70): correct (rel. diff 0.8% int8 /
0.3% bf16 vs fp32, per-expert path 0.4%) but 2.4-11x slower than the per-expert path
(T=6144: 308 vs 28 ms). Not used (VLLM_DS41_PREFILL_BATCH stays off).
"""
from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl

from .gguf_moe_decode import _f16
from .gguf_moe_prefill import _deq_part, _sub_i8, quantize_rows_i8
from .gguf_stream_moe import BLOCK_BYTES, _tables

BLOCK_M = 32
# (BLOCK_N, num_warps, NG) for the bf16 kernel, (BLOCK_N, num_warps) for int8, per (type, K)
_CFG = {(10, 2304): (128, 8, 8), (16, 5120): (128, 8, 8), (16, 2304): (128, 8, 8)}
_CFG_I8 = {(16, 5120): (64, 4)}


@triton.jit
def _deq_part_q2k(bp, G0: tl.constexpr, NG: tl.constexpr):
    """Q2_K groups G0 .. G0+NG-1 (8 values each) of the superblocks at bp [BN, 1]:
    float32 [BN, NG, 8]. Value v: 2-bit q = qs[32 (v // 128) + v % 32] >> 2 ((v % 128) // 32),
    scale byte scales[v // 16] (low nibble scale, high nibble min)."""
    g = G0 + tl.arange(0, NG)[None, :, None]
    j = tl.arange(0, 8)[None, None, :]
    v = g * 8 + j  # [1, NG, 8]
    r = v % 128
    bp3 = bp[:, :, None]
    q = tl.load(bp3 + 16 + 32 * (v // 128) + v % 32).to(tl.int32)
    sc = tl.load(bp3 + v // 16).to(tl.int32)
    d = _f16(bp3 + 80)
    dm = _f16(bp3 + 82)
    return d * (sc & 0xF).to(tl.float32) * ((q >> (2 * (r // 32))) & 3).to(tl.float32) \
        - dm * (sc >> 4).to(tl.float32)


@triton.jit
def _pf_mmq_kernel(x_ptr, w_ptr, map_ptr, y_ptr, sorted_ptr, eblk_ptr, ntpp_ptr, grid64_ptr,
                   sign_ptr, N, K, row_bytes, expert_stride, n_pairs, n_experts,
                   QTYPE: tl.constexpr, BB: tl.constexpr, BLOCK_M: tl.constexpr,
                   BLOCK_N: tl.constexpr, NG: tl.constexpr):
    """gguf_moe_prefill._mmq_kernel_k with a slot map and Q2_K."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(ntpp_ptr):  # unused moe_align blocks
        return
    e = tl.load(eblk_ptr + pid_m)
    if (e < 0) | (e >= n_experts):
        return
    s = tl.load(map_ptr + e)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(sorted_ptr + offs_m)
    pmask = pair < n_pairs
    pair = tl.where(pmask, pair, 0)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows = tl.where(rmask, rows, 0)
    row_base = w_ptr + s.to(tl.int64) * expert_stride + rows.to(tl.int64) * row_bytes
    xk = tl.arange(0, NG * 8)
    x_rows = x_ptr + pair.to(tl.int64)[:, None] * K + xk[None, :]
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kb in range(0, K // 256):
        bp = (row_base + kb * BB)[:, None]
        for c in tl.static_range(0, 32 // NG):
            if QTYPE == 10:
                wd = _deq_part_q2k(bp, c * NG, NG)
            else:
                wd = _deq_part(bp, c * NG, NG, grid64_ptr, sign_ptr, QTYPE)
            wt = tl.reshape(wd, (BLOCK_N, NG * 8))
            xv = tl.load(x_rows + kb * 256 + c * NG * 8, mask=pmask[:, None], other=0.0)
            acc += tl.dot(xv.to(tl.bfloat16), tl.trans(wt.to(tl.bfloat16)))
    tl.store(y_ptr + pair.to(tl.int64)[:, None] * N + rows[None, :], acc,
             mask=pmask[:, None] & rmask[None, :])


@triton.jit
def _pf_mmq_i8_kernel(xq_ptr, xs_ptr, w_ptr, map_ptr, y_ptr, sorted_ptr, eblk_ptr, ntpp_ptr,
                      grid64_ptr, N, K, row_bytes, expert_stride, n_pairs, n_experts,
                      BB: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """gguf_moe_prefill._mmq_i8_kernel (IQ2_XXS) with a slot map."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M >= tl.load(ntpp_ptr):
        return
    e = tl.load(eblk_ptr + pid_m)
    if (e < 0) | (e >= n_experts):
        return
    s = tl.load(map_ptr + e)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(sorted_ptr + offs_m)
    pmask = pair < n_pairs
    pair = tl.where(pmask, pair, 0).to(tl.int64)
    rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows = tl.where(rmask, rows, 0)
    row_base = w_ptr + s.to(tl.int64) * expert_stride + rows.to(tl.int64) * row_bytes
    k32 = tl.arange(0, 32)
    xq_rows = xq_ptr + pair[:, None] * K + k32[None, :]
    xs_rows = xs_ptr + pair * (K // 32)
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for kb in range(0, K // 256):
        bp = (row_base + kb * BB)[:, None]
        for j in tl.static_range(0, 8):
            v, s_lo, s_hi = _sub_i8(bp, j, grid64_ptr, 16)
            wq = tl.reshape(v, (BLOCK_N, 32)).to(tl.int8)
            a = tl.load(xq_rows + kb * 256 + j * 32, mask=pmask[:, None], other=0)
            sa = tl.load(xs_rows + kb * 8 + j, mask=pmask, other=0.0)
            dd = tl.dot(a, tl.trans(wq), out_dtype=tl.int32).to(tl.float32)
            acc += dd * sa[:, None] * tl.reshape(s_lo, (1, BLOCK_N))
    tl.store(y_ptr + pair[:, None] * N + rows[None, :], acc,
             mask=pmask[:, None] & rmask[None, :])


def _mmq(x, wv, smap, qtype, sorted_ids, eblk, ntpp, n_pairs, n_exp, N, K, rb, stride, xq=None):
    """One grouped GEMM: x [P, K] (pair rows) against the batch's experts. wv: uint8 tensor
    whose rows `stride` bytes apart start the matrix of each slot; smap: int32 [n_exp]."""
    dev = x.device
    y = torch.empty(n_pairs, N, dtype=torch.float32, device=dev)
    g64, sg = _tables(dev, qtype)
    nb = eblk.numel()
    if xq is not None:
        bn, nw = _CFG_I8[(qtype, K)]
        _pf_mmq_i8_kernel[(nb, triton.cdiv(N, bn))](
            xq[0], xq[1], wv, smap, y, sorted_ids, eblk, ntpp, g64, N, K, rb, stride,
            n_pairs, n_exp, BB=BLOCK_BYTES[qtype], BLOCK_M=BLOCK_M, BLOCK_N=bn, num_warps=nw)
    else:
        bn, nw, ng = _CFG.get((qtype, K), (64, 4, 8))
        _pf_mmq_kernel[(nb, triton.cdiv(N, bn))](
            x, wv, smap, y, sorted_ids, eblk, ntpp, g64, sg, N, K, rb, stride, n_pairs, n_exp,
            QTYPE=qtype, BB=BLOCK_BYTES[qtype], BLOCK_M=BLOCK_M, BLOCK_N=bn, NG=ng,
            num_warps=nw)
    return y


def quantize_x(x: torch.Tensor):
    """int8 activations for the gate/up kernel; once per layer, shared by its batches."""
    return quantize_rows_i8(x)


def prefill_batch(x, xq, idx, w, out, src, stride: int, rows: dict, lay, limit: float,
                  n_experts_total: int) -> int:
    """out[t] += sum over this batch's experts e routed for token t: w[t, j] * expert_e(x[t]).

    src: uint8 tensor (the pool, or the P2P staging buffer) whose row r * stride holds an
    expert block; rows: {expert id: r}. xq: quantize_x(x) or None (bf16 gate/up kernel).
    Returns the number of (token, expert) pairs computed."""
    from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size

    H, I = lay["hidden"], lay["inter"]
    o, qt, rb = lay["offsets"], lay["qtypes"], lay["row_bytes"]
    dev = x.device
    es = list(rows)
    lut = np.full(n_experts_total, -1, dtype=np.int32)
    lut[es] = np.arange(len(es), dtype=np.int32)
    smap = torch.from_numpy(np.array([rows[e] for e in es], dtype=np.int32)).to(dev)
    idx_b = torch.from_numpy(lut).to(dev)[idx.long()]
    tok, kk = (idx_b >= 0).nonzero(as_tuple=True)
    P = tok.numel()
    if P == 0:
        return 0
    eid = idx_b[tok, kk].view(-1, 1)
    s_ids, eblk, ntpp = moe_align_block_size(eid, BLOCK_M, len(es))
    base = src.data_ptr()
    w13v = src.view(-1)[o["w13_weight"]:]
    w2v = src.view(-1)[o["w2_weight"]:]
    assert w13v.data_ptr() == base + o["w13_weight"]
    if xq is not None and qt["w13"] == 16 and (16, H) in _CFG_I8:
        h = _mmq(None if xq is None else x, w13v, smap, qt["w13"], s_ids, eblk, ntpp, P, len(es),
                 2 * I, H, rb["w13"], stride, xq=(xq[0][tok].contiguous(), xq[1][tok].contiguous()))
    else:
        h = _mmq(x[tok].contiguous(), w13v, smap, qt["w13"], s_ids, eblk, ntpp, P, len(es),
                 2 * I, H, rb["w13"], stride)
    gate, up = h.chunk(2, dim=-1)
    if limit:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    a = (torch.nn.functional.silu(gate) * up).to(x.dtype)
    y = _mmq(a, w2v, smap, qt["w2"], s_ids, eblk, ntpp, P, len(es), H, I, rb["w2"], stride)
    out.index_add_(0, tok, y * w[tok, kk, None].float())
    return P
