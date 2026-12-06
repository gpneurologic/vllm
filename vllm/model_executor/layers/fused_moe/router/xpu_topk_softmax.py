# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Softmax top-k routing for decode-sized batches on XPU in one Triton program per token.

The SYCL `topk_softmax` (TopKGating<16, 512, ...>) takes ~12 us per MoE layer on an Arc Pro
B70 for 5 tokens x 512 experts, top-10 (Qwen3.8 Flash Next, MTP 4 verify step); this kernel
reads the row once, takes the fp32 softmax, picks the top k by repeated max (lowest index on
ties, as the SYCL kernel) and writes the same three outputs (weights fp32, expert ids int32,
and the k * M + t source-row indices), including the padding-row convention (ids -1,
weight 0). `VLLM_XPU_TOPK_FUSED=0` turns it off.
"""

import os

import torch

from vllm.triton_utils import tl, triton

ENABLED = os.environ.get("VLLM_XPU_TOPK_FUSED", "1") == "1"
MAX_TOKENS = int(os.environ.get("VLLM_XPU_TOPK_FUSED_MAX_TOKENS", "64"))


@triton.jit
def _topk_softmax_kernel(g_ptr, g_stride, w_ptr, i_ptr, s_ptr, pad_ptr, M,
                         E: tl.constexpr, K: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr,
                         RENORM: tl.constexpr, HAS_PAD: tl.constexpr):
    t = tl.program_id(0)
    offs = tl.arange(0, BE)
    x = tl.load(g_ptr + t * g_stride + offs, mask=offs < E, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    ex = tl.exp(x - m)
    p = ex / tl.sum(ex, axis=0)
    cur = tl.where(offs < E, p, -1.0)
    ko = tl.arange(0, BK)
    ws = tl.zeros([BK], dtype=tl.float32)
    ids = tl.zeros([BK], dtype=tl.int32)
    for k in tl.static_range(K):
        v, a = tl.max(cur, axis=0, return_indices=True, return_indices_tie_break_left=True)
        ws = tl.where(ko == k, v, ws)
        ids = tl.where(ko == k, a.to(tl.int32), ids)
        cur = tl.where(offs == a, -2.0, cur)
    if RENORM:
        ws = ws / tl.sum(tl.where(ko < K, ws, 0.0), axis=0)
    if HAS_PAD:
        pad = tl.load(pad_ptr + t).to(tl.int1)
        ids = tl.where(pad, -1, ids)
        ws = tl.where(pad, 0.0, ws)
    km = ko < K
    tl.store(w_ptr + t * K + ko, ws, mask=km)
    tl.store(i_ptr + t * K + ko, ids, mask=km)
    tl.store(s_ptr + t * K + ko, ko * M + t, mask=km)


def applies(topk_weights: torch.Tensor, topk_indices: torch.Tensor,
            token_expert_indices: torch.Tensor, gating_output: torch.Tensor) -> bool:
    return (ENABLED
            and gating_output.dim() == 2
            and 0 < gating_output.shape[0] <= MAX_TOKENS
            and gating_output.shape[1] <= 1024
            and gating_output.stride(1) == 1
            and topk_indices.shape[-1] <= 32
            and topk_weights.dtype == torch.float32
            and topk_indices.dtype == torch.int32
            and token_expert_indices.dtype == torch.int32
            and topk_weights.is_contiguous() and topk_indices.is_contiguous()
            and token_expert_indices.is_contiguous())


def topk_softmax(topk_weights: torch.Tensor, topk_indices: torch.Tensor,
                 token_expert_indices: torch.Tensor, gating_output: torch.Tensor,
                 renormalize: bool, is_padding: torch.Tensor | None) -> None:
    M, E = gating_output.shape
    K = topk_indices.shape[1]
    has_pad = is_padding is not None
    _topk_softmax_kernel[(M,)](
        gating_output, gating_output.stride(0), topk_weights, topk_indices,
        token_expert_indices, is_padding if has_pad else topk_indices, M,
        E=E, K=K, BE=triton.next_power_of_2(E), BK=triton.next_power_of_2(K),
        RENORM=renormalize, HAS_PAD=has_pad, num_warps=4,
    )
