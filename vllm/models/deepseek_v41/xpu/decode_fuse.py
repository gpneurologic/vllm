# SPDX-License-Identifier: Apache-2.0
"""Decode-step fusions for DeepSeek V4.1 on XPU (2026-12-05, phase 28 profile).

- `router_logits`: fp32 router logits x @ gate.T straight from the bf16 gate weight and bf16
  activations, all tokens in one pass over the weight. Replaces `F.linear(x.float(),
  gate.weight.float())`, which converted the 384 x 5120 gate weight to fp32 on every call
  (25 us per layer per step) before an fp32 GEMM.
- `swiglu_clamp`: SiluAndMulWithClamp in one launch (fp32 math, one rounding), instead of
  the ~7 elementwise bf16 launches of its forward_native on XPU.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Tokens up to which the fused kernels run (decode, verify, a few chats).
MAX_T = int(os.environ.get("VLLM_DS41_FUSE_MAX_T", "8"))


@triton.jit
def _router_kernel(x_ptr, w_ptr, y_ptr, E, K, sx, sw, T,
                   T_P: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
    pe = tl.program_id(0)
    es = pe * BLOCK_E + tl.arange(0, BLOCK_E)
    em = es < E
    ts = tl.arange(0, T_P)
    tm = ts < T
    acc = tl.zeros([T_P, BLOCK_E], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        km = ks < K
        w = tl.load(w_ptr + es[:, None] * sw + ks[None, :], mask=em[:, None] & km[None, :],
                    other=0.0).to(tl.float32)
        x = tl.load(x_ptr + ts[:, None] * sx + ks[None, :], mask=tm[:, None] & km[None, :],
                    other=0.0).to(tl.float32)
        acc += tl.sum(w[None, :, :] * x[:, None, :], axis=2)
    tl.store(y_ptr + ts[:, None] * E + es[None, :], acc, mask=tm[:, None] & em[None, :])


ROUTER_CFG = tuple(int(v) for v in
                   os.environ.get("VLLM_DS41_ROUTER_CFG", "4,512,4").split(","))


def router_logits(x: torch.Tensor, w: torch.Tensor, cfg=None) -> torch.Tensor:
    """fp32 [T, E] = x [T, K] @ w [E, K].T, both read in their stored dtype."""
    T, K = x.shape
    E = w.shape[0]
    assert w.shape[1] == K and w.stride(1) == 1 and x.stride(1) == 1
    block_e, block_k, nw = cfg or ROUTER_CFG
    y = torch.empty(T, E, dtype=torch.float32, device=x.device)
    _router_kernel[(triton.cdiv(E, block_e),)](
        x, w, y, E, K, x.stride(0), w.stride(0), T,
        T_P=max(triton.next_power_of_2(T), 1), BLOCK_E=block_e, BLOCK_K=block_k, num_warps=nw)
    return y


@triton.jit
def _swiglu_clamp_kernel(x_ptr, o_ptr, D, sx, so, limit, alpha, beta,
                         HAS_LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < D
    g = tl.load(x_ptr + t * sx + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + t * sx + D + c, mask=m, other=0.0).to(tl.float32)
    if HAS_LIMIT:
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
    o = g * tl.sigmoid(alpha * g) * (u + beta)
    tl.store(o_ptr + t * so + c, o.to(o_ptr.dtype.element_ty), mask=m)


def swiglu_clamp(x: torch.Tensor, limit: float, alpha: float = 1.0,
                 beta: float = 0.0) -> torch.Tensor:
    """gate = clamp(x[:, :d], max=limit), up = clamp(x[:, d:], -limit, limit),
    out = gate * sigmoid(alpha * gate) * (up + beta); x [T, 2d] -> [T, d]."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    T, D2 = x2.shape
    d = D2 // 2
    out = torch.empty(T, d, dtype=x.dtype, device=x.device)
    if T:
        _swiglu_clamp_kernel[(T, triton.cdiv(d, 1024))](
            x2, out, d, x2.stride(0), out.stride(0), float(limit or 0.0), float(alpha),
            float(beta), HAS_LIMIT=bool(limit), BLOCK=1024)
    return out.view(*shp[:-1], d)


def install_swiglu_clamp() -> None:
    """SiluAndMulWithClamp.forward_xpu -> swiglu_clamp for up to MAX_T tokens."""
    from vllm.model_executor.layers.activation import SiluAndMulWithClamp

    if getattr(SiluAndMulWithClamp, "_ds41_fused", False):
        return
    native = SiluAndMulWithClamp.forward_native

    def forward_xpu(self, x):
        if x.numel() and x.reshape(-1, x.shape[-1]).shape[0] <= MAX_T:
            return swiglu_clamp(x, self.swiglu_limit, self.alpha, self.beta)
        return native(self, x)

    SiluAndMulWithClamp.forward_xpu = forward_xpu
    SiluAndMulWithClamp._ds41_fused = True


# --- INT4 (W4A16, int4_linear.py format) GEMV for decode batches --------------------------------
@triton.jit
def _int4_gemv_kernel(x_ptr, p_ptr, s_ptr, y_ptr, N, K8, sx, sp, ss, n_tok,
                      BLOCK_N: tl.constexpr, BLOCK_K8: tl.constexpr, K_PER: tl.constexpr,
                      GROUP: tl.constexpr):
    """y[pk, t, n] = sum_k x[t, k] * (q[n, k] - 8) * s[k // GROUP, n] over this program's K range;
    q packed 8 per int32 along K (nibble j of word i = k 8i + j)."""
    t = tl.program_id(0)
    pn = tl.program_id(1)
    pk = tl.program_id(2)
    rows = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rows < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for it in range(K_PER):
        ii = (pk * K_PER + it) * BLOCK_K8 + tl.arange(0, BLOCK_K8)
        im = ii < K8
        p = tl.load(p_ptr + rows[:, None] * sp + ii[None, :], mask=rm[:, None] & im[None, :],
                    other=0)
        part = tl.zeros([BLOCK_N, BLOCK_K8], dtype=tl.float32)
        for j in tl.static_range(8):
            xj = tl.load(x_ptr + t * sx + ii * 8 + j, mask=im, other=0.0).to(tl.float32)
            qj = ((p >> (4 * j)) & 0xF).to(tl.float32) - 8.0
            part += qj * xj[None, :]
        sc = tl.load(s_ptr + ((ii * 8) // GROUP)[None, :] * ss + rows[:, None],
                     mask=rm[:, None] & im[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(part * sc, axis=1)
    tl.store(y_ptr + (pk * n_tok + t) * N + rows, acc, mask=rm)


@triton.jit
def _sum_cast_kernel(y_ptr, o_ptr, M, n_split, BLOCK: tl.constexpr):
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = c < M
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in range(n_split):
        acc += tl.load(y_ptr + s * M + c, mask=m, other=0.0)
    tl.store(o_ptr + c, acc.to(o_ptr.dtype.element_ty), mask=m)


def int4_gemv(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int,
              cfg, out_dtype=torch.bfloat16) -> torch.Tensor:
    """x [T, K] (bf16), packed int32 [N, K/8], scales [K/group, N] -> [T, N] out_dtype."""
    T, K = x.shape
    N, K8 = packed.shape
    assert K8 * 8 == K and packed.stride(1) == 1 and scales.stride(1) == 1
    bn, bk8, kp, nw = cfg
    split = triton.cdiv(triton.cdiv(K8, bk8), kp)
    y = torch.empty(split, T, N, dtype=torch.float32, device=x.device)
    _int4_gemv_kernel[(T, triton.cdiv(N, bn), split)](
        x, packed, scales, y, N, K8, x.stride(0), packed.stride(0), scales.stride(0), T,
        BLOCK_N=bn, BLOCK_K8=bk8, K_PER=kp, GROUP=group, num_warps=nw)
    out = torch.empty(T, N, dtype=out_dtype, device=x.device)
    M = T * N
    _sum_cast_kernel[(triton.cdiv(M, 1024),)](y, out, M, split, BLOCK=1024)
    return out


# --- routing top-k: sqrt(softplus) scores, top-k on scores + bias, renormalized ---------------
@triton.jit
def _topk_softplus_kernel(l_ptr, b_ptr, w_ptr, i_ptr, E, scale,
                          K_TOP: tl.constexpr, K_P: tl.constexpr, E_P: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, E_P)
    m = e < E
    lg = tl.load(l_ptr + t * E + e, mask=m, other=0.0)
    sp = tl.where(lg > 20.0, lg, tl.log(1.0 + tl.exp(tl.minimum(lg, 20.0))))
    sc = tl.sqrt(sp)
    sel = tl.where(m, sc + tl.load(b_ptr + e, mask=m, other=0.0), float("-inf"))
    kk = tl.arange(0, K_P)
    wv = tl.zeros([K_P], dtype=tl.float32)
    iv = tl.zeros([K_P], dtype=tl.int32)
    for j in tl.static_range(K_TOP):
        mx = tl.max(sel, axis=0)
        am = tl.min(tl.where(sel == mx, e, E_P), axis=0)
        wj = tl.sum(tl.where(e == am, sc, 0.0), axis=0)
        wv = tl.where(kk == j, wj, wv)
        iv = tl.where(kk == j, am, iv)
        sel = tl.where(e == am, float("-inf"), sel)
    wv = wv / (tl.sum(wv, axis=0) + 1e-20) * scale
    km = kk < K_TOP
    tl.store(w_ptr + t * K_TOP + kk, wv, mask=km)
    tl.store(i_ptr + t * K_TOP + kk, iv, mask=km)


def topk_softplus_sqrt(logits: torch.Tensor, bias: torch.Tensor, k: int,
                       scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(weights fp32 [T, k], expert ids int32 [T, k]) as ops.topk_hash_softplus_sqrt with
    renormalize=True: top-k of sqrt(softplus(logits)) + bias, weights from the unbiased
    scores, renormalized and scaled."""
    T, E = logits.shape
    w = torch.empty(T, k, dtype=torch.float32, device=logits.device)
    idx = torch.empty(T, k, dtype=torch.int32, device=logits.device)
    if T:
        _topk_softplus_kernel[(T,)](logits.contiguous(), bias, w, idx, E, float(scale),
                                    K_TOP=k, K_P=triton.next_power_of_2(k),
                                    E_P=triton.next_power_of_2(E), num_warps=4)
    return w, idx
