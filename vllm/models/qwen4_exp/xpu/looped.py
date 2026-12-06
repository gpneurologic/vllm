# SPDX-License-Identifier: Apache-2.0
"""Looped (recurrent-depth) Qwen3.8 Flash Next on XPU.

Runs the core layers [16, 32) T times with the adapter published as
alesha-pro/Looped-Qwen3.8-Flash-Next: a separate safetensors file, the base
checkpoint is not changed. These classes are used only when VLLM_LOOPED_CKPT
is set (see ``vllm/models/qwen4_exp/__init__.py``); otherwise the stock
classes load as before.

Pass p >= 1 runs extra copies of the core layers. They share every weight
with the main layers but own their KV cache, GDN state and QSA indexer
caches, and add per-pass LoRAs (GDN, QSA, MoE router, shared expert), a gated
workspace entry before the pass and a cross-pass mixer before each layer.
Coda LoRAs go on the main layers [32, 40) when T >= 2.

Port of the reference plugin (vllm_looped_qwen38, TP=1 on CUDA) to this
branch:
  - LoRAs follow tensor parallelism: output sections are padded with the
    same dummy heads as ``tp_pad`` and split per rank; row-parallel LoRAs
    add this rank's partial product before the existing all-reduce, so
    no extra communication.
  - Deferred hyper-connection combines are materialized where the loop
    needs the multi-stream state (anchor, each pass output).
  - Extra MoE runners reuse the routed experts (no extra expert memory).
  - LoopCD-Hidden: after the last pass, h = m + omega * (m - m_ref), RMS
    matched to m (FP32), applied to every token (this adapter's config names
    no think tokens, so the reference gates it only by a global flag). The
    outlier mask, per-token think gating and the Riccati guard are not
    ported (all off in this adapter's config).

Env:
  VLLM_LOOPED_CKPT        adapter .safetensors; the .json beside it holds
                          the loop config
  VLLM_LOOPED_NUM_PASSES  T (default 2; 1 runs the stock model exactly)
  VLLM_LOOPED_CD_OMEGA    LoopCD omega (default: the .json's loop_cd_omega,
                          else 0.15 from T=3); with it set, or T >= 3, the
                          LoopCD ops are in the model and omega can be
                          changed live (LoopedWorkerExtension)
  VLLM_LOOPED_CD_REF      prev (default) or first: what the last pass is
                          extrapolated away from
  VLLM_LOOPED_CD_RMS_MATCH  1 (default) / 0
  VLLM_LOOPED_THINKING    1 (default) / 0: 0 turns LoopCD off
"""

import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_pp_group,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear
from vllm.model_executor.models import qwen3_next as _qwen3_next
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.tp_pad import get_plan

from . import model as _m
from .ops.sequence_parallel import sp_shard

logger = init_logger(__name__)

ENV_CKPT = "VLLM_LOOPED_CKPT"


# --------------------------------------------------------------------------
# Config


@dataclass
class LoopConfig:
    ckpt: str
    num_passes: int
    core_start: int
    core_end: int
    mixer_rank: int
    entry_rank: int
    lora_alpha: float
    coda_lora_layers: int
    per_pass: bool
    fp32_lora: bool
    max_slot: int | None
    cd_omega: float = 0.0  # effective (0 when VLLM_LOOPED_THINKING=0)
    cd_ref: str = "prev"
    cd_rms: bool = True
    cd_ops: bool = False  # LoopCD ops present (omega can change live)


def enabled() -> bool:
    return bool(os.environ.get(ENV_CKPT, "").strip())


def resolve_loop_config() -> LoopConfig:
    ckpt = os.environ.get(ENV_CKPT, "").strip()
    if not ckpt or not Path(ckpt).is_file():
        raise FileNotFoundError(f"{ENV_CKPT}={ckpt!r}: adapter file not found")
    meta_path = Path(ckpt).with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    lc = meta.get("loop_config", meta)
    mode = str(lc.get("mode", "gated_workspace"))
    if mode != "gated_workspace":
        raise NotImplementedError(f"looped mode {mode!r}: only gated_workspace is ported")
    num_passes = int(os.environ.get("VLLM_LOOPED_NUM_PASSES", "").strip() or 2)
    if num_passes < 1:
        raise ValueError("VLLM_LOOPED_NUM_PASSES must be >= 1")
    env = lambda k: os.environ.get(k, "").strip()  # noqa: E731
    omega_env = env("VLLM_LOOPED_CD_OMEGA")
    if omega_env:
        omega = float(omega_env)
    elif "loop_cd_omega" in lc:
        omega = float(lc["loop_cd_omega"])
    else:
        omega = 0.15 if num_passes >= 3 else 0.0
    think = env("VLLM_LOOPED_THINKING")
    cd_thinking = (
        think.lower() not in ("0", "false", "no", "off")
        if think
        else bool(lc.get("loop_cd_thinking", True))
    )
    cd_ref = env("VLLM_LOOPED_CD_REF") or str(lc.get("loop_cd_ref", "prev"))
    if cd_ref not in ("prev", "first"):
        raise ValueError(f"VLLM_LOOPED_CD_REF={cd_ref!r}: prev or first")
    rms = env("VLLM_LOOPED_CD_RMS_MATCH")
    cd_rms = rms not in ("0", "false", "False") if rms else bool(lc.get("loop_cd_rms_match", True))
    outlier = float(env("VLLM_LOOPED_CD_OUTLIER_THRESH") or lc.get("loop_cd_outlier_thresh", 0.0))
    riccati = float(env("VLLM_LOOPED_RICCATI_RHO_GUARD") or lc.get("riccati_rho_guard", 0.0))
    if outlier != 0.0 or riccati != 0.0:
        raise NotImplementedError("looped: LoopCD outlier mask / Riccati guard are not ported")
    if lc.get("think_start_token_id") is not None or env("VLLM_LOOPED_THINK_START_ID"):
        raise NotImplementedError("looped: per-token think gating of LoopCD is not ported")
    t_max = meta.get("T_max", lc.get("T_max", lc.get("t_max")))
    max_slot = max(0, int(t_max) - 2) if t_max is not None and int(t_max) >= 2 else None
    return LoopConfig(
        ckpt=ckpt,
        num_passes=num_passes,
        core_start=int(lc.get("core_start", 16)),
        core_end=int(lc.get("core_end", 32)),
        mixer_rank=int(lc.get("mixer_rank", 128)),
        entry_rank=int(lc.get("entry_rank", 128)),
        lora_alpha=float(lc.get("lora_alpha", 32.0)),
        coda_lora_layers=int(lc.get("coda_lora_layers", 8)),
        per_pass=bool(lc.get("per_pass_conditioning", True)),
        fp32_lora=bool(lc.get("fp32_lora_eval", False)),
        max_slot=max_slot,
        cd_omega=omega if cd_thinking else 0.0,
        cd_ref=cd_ref,
        cd_rms=cd_rms,
        cd_ops=num_passes >= 2 and (omega != 0.0 or bool(omega_env) or num_passes >= 3),
    )


def _clamp_slot(idx: int, n_slots: int, max_slot: int | None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


# --------------------------------------------------------------------------
# Loop modules (FP32, as in the reference)


class _GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm (no Gemma +1), FP32 weight."""

    def __init__(self, dims: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x.reshape(*x.shape[:-1], -1, self.group_size)
        g = g * torch.rsqrt(torch.mean(g * g, dim=-1, keepdim=True) + self.eps)
        return g.reshape(x.shape) * self.weight


def _rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    g = x.reshape(*x.shape[:-1], hc_count, x.shape[-1] // hc_count)
    rms = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True) + eps)
    return rms.expand_as(g).reshape(x.shape)


class WorkspaceEntry(nn.Module):
    """Gated workspace entry: the input of pass p from the anchor (prelude
    output) and the previous pass's output, all 4 HC streams."""

    def __init__(self, hidden: int, hc_count: int, rank: int, eps: float) -> None:
        super().__init__()
        self.hc_count = hc_count
        d = hidden * hc_count
        self.norm_s = _GroupedRMSNorm(d, hidden, eps)
        self.norm_a = _GroupedRMSNorm(d, hidden, eps)
        f32 = torch.float32
        self.register_buffer("entry_a_t", torch.zeros(2 * d, rank, dtype=f32))
        self.register_buffer("entry_b_t", torch.zeros(rank, d, dtype=f32))
        self.register_buffer("gs_eff", torch.zeros(d, dtype=f32))
        self.register_buffer("gm_eff", torch.zeros(d, dtype=f32))

    @torch.no_grad()
    def load(self, t: "_Tensors", p_idx: int, rem_idx: int, cfg: LoopConfig) -> None:
        k = "workspace_entry."
        gs = t[k + "g_state_base"].float().clone()
        gm = t[k + "g_mix_base"].float().clone()
        if cfg.per_pass and (k + "g_state_pass") in t:
            ns = t.shape(k + "g_state_pass")[0]
            pi = _clamp_slot(p_idx, ns, cfg.max_slot)
            ri = _clamp_slot(rem_idx, ns, cfg.max_slot)
            gs += t[k + "g_state_pass"][pi].float() + t[k + "g_state_rem"][ri].float()
            gm += t[k + "g_mix_pass"][pi].float() + t[k + "g_mix_rem"][ri].float()
        _copy(self.norm_s.weight, t[k + "norm_s.weight"])
        _copy(self.norm_a.weight, t[k + "norm_a.weight"])
        _copy(self.entry_a_t, t[k + "entry_a"].float().t())
        _copy(self.entry_b_t, t[k + "entry_b"].float().t())
        _copy(self.gs_eff, torch.tanh(gs))
        _copy(self.gm_eff, gm)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        af, sf = anchor.float(), s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * _rms_per_stream(af, self.hc_count)
        delta = (torch.cat([ns, na], dim=-1) @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(anchor.dtype)


class CrossPassMixer(nn.Module):
    """Before each layer of pass p: mixes in the previous pass's output."""

    def __init__(self, hidden: int, hc_count: int, rank: int, eps: float) -> None:
        super().__init__()
        d = hidden * hc_count
        self.norm = _GroupedRMSNorm(d, hidden, eps)
        f32 = torch.float32
        self.register_buffer("mix_a_t", torch.zeros(d, rank, dtype=f32))
        self.register_buffer("mix_b_t", torch.zeros(rank, d, dtype=f32))
        self.register_buffer("g_eff", torch.zeros(d, dtype=f32))
        self.register_buffer("dk_eff", torch.zeros(d, dtype=f32))

    @torch.no_grad()
    def load(
        self, t: "_Tensors", step: int, p_idx: int, rem_idx: int, cfg: LoopConfig
    ) -> None:
        k = f"core_steps.{step}.mixer."
        g = t[k + "gamma"].float().clone()
        dk = t[k + "delta_kappa"].float().clone()
        if cfg.per_pass and (k + "gamma_pass") in t:
            ns = t.shape(k + "gamma_pass")[0]
            pi = _clamp_slot(p_idx, ns, cfg.max_slot)
            ri = _clamp_slot(rem_idx, ns, cfg.max_slot)
            g += t[k + "gamma_pass"][pi].float() + t[k + "gamma_rem"][ri].float()
            dk += t[k + "dkappa_pass"][pi].float() + t[k + "dkappa_rem"][ri].float()
        _copy(self.norm.weight, t[k + "norm.weight"])
        _copy(self.mix_a_t, t[k + "mix_a"].float().t())
        _copy(self.mix_b_t, t[k + "mix_b"].float().t())
        _copy(self.g_eff, g)
        _copy(self.dk_eff, dk)

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        return (xf + self.dk_eff * xf + self.g_eff * delta).to(x.dtype)


def _copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(f"looped adapter: shape {tuple(src.shape)} != {tuple(dst.shape)}")
    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


# --------------------------------------------------------------------------
# TP-aware LoRA wrappers


class ColumnLoRA(nn.Module):
    """base(x) + (x @ A) @ B, B holding this rank's output columns.

    Not a LinearBase and no ``quant_method``: the loader processes ``base``
    once, under the name it has in the main layer."""

    def __init__(self, base: nn.Module, a_t: torch.Tensor, b_t: torch.Tensor) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("lora_a_t", a_t, persistent=False)
        self.register_buffer("lora_b_t", b_t, persistent=False)

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        out, bias = res if isinstance(res, tuple) else (res, None)
        delta = (x.to(self.lora_a_t.dtype) @ self.lora_a_t) @ self.lora_b_t
        out = out + delta.to(out.dtype)
        return (out, bias) if isinstance(res, tuple) else out


class RowLoRA(nn.Module):
    """RowParallelLinear with a LoRA whose A rows are this rank's input slice:
    the partial (x_r @ A_r) @ B is added before the layer's own all-reduce,
    which then sums it over the ranks to (x @ A) @ B."""

    def __init__(self, base: RowParallelLinear, a_t: torch.Tensor, b_t: torch.Tensor) -> None:
        super().__init__()
        if type(base).forward is not RowParallelLinear.forward:
            raise TypeError(f"RowLoRA: {type(base).__name__} overrides forward")
        self.base = base
        self.register_buffer("lora_a_t", a_t, persistent=False)
        self.register_buffer("lora_b_t", b_t, persistent=False)

    def forward(self, input_: torch.Tensor):
        base = self.base
        if base.input_is_parallel:
            x = input_
        else:
            x = split_tensor_along_last_dim(input_, num_partitions=base.tp_size)[
                base.tp_rank
            ].contiguous()
        bias_ = None if (base.tp_rank > 0 or base.skip_bias_add) else base.bias
        out = base.quant_method.apply(base, x, bias_)
        delta = (x.to(self.lora_a_t.dtype) @ self.lora_a_t) @ self.lora_b_t
        out = out + delta.to(out.dtype)
        if base.reduce_results and base.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        if not base.return_bias:
            return out
        return out, (base.bias if base.skip_bias_add else None)


def _tp(base: nn.Module) -> tuple[int, int]:
    if isinstance(base, ReplicatedLinear):
        return 0, 1
    return int(getattr(base, "tp_rank", 0)), int(getattr(base, "tp_size", 1))


def _local(m: torch.Tensor, segs, rank: int, tp: int, dim: int, kv_heads=None) -> torch.Tensor:
    """Pad each (old, new) segment of ``m`` along ``dim`` with zeros at its end
    (the tp_pad dummy heads), then take this rank's chunk of every segment.
    ``kv_heads`` = (heads, head_dim) for a KV section that may be replicated
    over ranks (fewer heads than ranks)."""
    parts, start = [], 0
    for old, new in segs:
        seg = m.narrow(dim, start, old)
        start += old
        if new > old:
            shape = list(seg.shape)
            shape[dim] = new - old
            seg = torch.cat([seg, seg.new_zeros(shape)], dim=dim)
        if kv_heads is not None and kv_heads[0] < tp:
            heads, hd = kv_heads
            head = rank // (tp // heads)
            parts.append(seg.narrow(dim, head * hd, hd))
            continue
        if new % tp:
            raise ValueError(f"looped LoRA: segment {new} does not split over {tp} ranks")
        c = new // tp
        parts.append(seg.narrow(dim, rank * c, c))
    if start != m.shape[dim]:
        raise ValueError(f"looped LoRA: segments {segs} != dim {dim} of {tuple(m.shape)}")
    return torch.cat(parts, dim=dim)


def _wrap_column(owner: nn.Module, attr: str, pieces, dtype, device) -> int:
    """pieces: [(pair | None, segs, kv_heads | None)], in the base's output
    section order. One wrapper with a block-diagonal B covers them all."""
    base = getattr(owner, attr)
    if isinstance(base, (ColumnLoRA, RowLoRA)):
        raise RuntimeError(f"looped LoRA: {attr} is already wrapped")
    rank, tp = _tp(base)
    a_cols, b_blocks, widths = [], [], []
    for pair, segs, kv in pieces:
        w = sum(n for _, n in segs) // tp if kv is None or kv[0] >= tp else kv[1] * len(segs)
        widths.append(w)
        if pair is None:
            a_cols.append(None)
            b_blocks.append(None)
            continue
        a_t, b_t = pair  # [in, r], [r, out]
        a_cols.append(a_t)
        b_blocks.append(_local(b_t, segs, rank, tp, dim=1, kv_heads=kv))
    if all(a is None for a in a_cols):
        return 0
    out_local = sum(widths)
    expect = getattr(base, "output_size_per_partition", None)
    if expect is not None and int(expect) != out_local:
        raise ValueError(f"looped LoRA: {attr} local width {expect} != LoRA layout {out_local}")
    a_all = torch.cat([a for a in a_cols if a is not None], dim=1)
    b_all = a_all.new_zeros(a_all.shape[1], out_local)
    r0 = c0 = 0
    for a, b, w in zip(a_cols, b_blocks, widths):
        if a is not None:
            b_all[r0 : r0 + a.shape[1], c0 : c0 + w] = b
            r0 += a.shape[1]
        c0 += w
    wrapper = ColumnLoRA(
        base,
        a_all.to(device=device, dtype=dtype).contiguous(),
        b_all.to(device=device, dtype=dtype).contiguous(),
    )
    setattr(owner, attr, wrapper)
    return sum(a is not None for a in a_cols)


def _wrap_row(owner: nn.Module, attr: str, pair, segs, dtype, device) -> int:
    if pair is None:
        return 0
    base = getattr(owner, attr)
    if not isinstance(base, RowParallelLinear):
        raise TypeError(f"looped LoRA: {attr} is {type(base).__name__}, not RowParallelLinear")
    rank, tp = _tp(base)
    a_t, b_t = pair
    a_local = _local(a_t, segs, rank, tp, dim=0)
    expect = getattr(base, "input_size_per_partition", None)
    if expect is not None and int(expect) != a_local.shape[0]:
        raise ValueError(f"looped LoRA: {attr} local input {expect} != {a_local.shape[0]}")
    setattr(
        owner,
        attr,
        RowLoRA(
            base,
            a_local.to(device=device, dtype=dtype).contiguous(),
            b_t.to(device=device, dtype=dtype).contiguous(),
        ),
    )
    return 1


# --------------------------------------------------------------------------
# Adapter tensors


class _Tensors:
    """Lazy view of the adapter safetensors (each rank reads only what it uses)."""

    def __init__(self, path: str) -> None:
        from safetensors import safe_open

        self._f = safe_open(path, framework="pt", device="cpu")
        self._keys = set(self._f.keys())

    def __contains__(self, k: str) -> bool:
        return k in self._keys

    def __getitem__(self, k: str) -> torch.Tensor:
        return self._f.get_tensor(k)

    def shape(self, k: str) -> list[int]:
        return list(self._f.get_slice(k).get_shape())


def _fold(t: _Tensors, key: str, cfg: LoopConfig, p_idx: int | None, rem_idx: int | None):
    """(a_t [in, r], b_eff_t [r, out]) in FP32 with alpha/r and the per-pass
    gate 1 + pass_delta[p] + rem_delta[rem] folded into B; None if absent."""
    ka, kb = key + ".lora_a", key + ".lora_b"
    if ka not in t or kb not in t:
        return None
    a = t[ka].float()  # [r, in]
    b = t[kb].float()  # [out, r]
    r = a.shape[0]
    alpha = cfg.lora_alpha
    scale = (alpha / r) if (r > 0 and alpha > 0) else (1.0 if r > 0 else 0.0)
    gate = torch.ones(r, dtype=torch.float32)
    if cfg.per_pass and p_idx is not None and rem_idx is not None:
        kp, kr = key + ".pass_delta", key + ".rem_delta"
        if kp in t and kr in t:
            ns = t.shape(kp)[0]
            gate = gate + t[kp][_clamp_slot(p_idx, ns, cfg.max_slot)].float()
            gate = gate + t[kr][_clamp_slot(rem_idx, ns, cfg.max_slot)].float()
    b = b * (gate * scale).unsqueeze(0)
    return a.t().contiguous(), b.t().contiguous()


def _dims(config) -> dict:
    """Unpadded and padded (TP) sizes; tp_pad's plan when it padded the config."""
    plan = get_plan(config)
    if plan is not None and plan.get("arch") != "gemma4":
        return dict(plan)
    h = int(config.num_attention_heads)
    kv = int(config.num_key_value_heads)
    lk = int(config.linear_num_key_heads)
    lv = int(config.linear_num_value_heads)
    return dict(
        H=h, H2=h, KV=kv, KV2=kv, D=int(config.head_dim), gate=2,
        LK=lk, LK2=lk, LV=lv, LV2=lv,
        DK=int(config.linear_key_head_dim), DV=int(config.linear_value_head_dim),
    )


def _attach_layer_loras(layer, t, key, cfg, p_idx, rem_idx, config, dtype, device) -> int:
    p = _dims(config)
    fold = lambda name: _fold(t, f"{key}.{name}", cfg, p_idx, rem_idx)  # noqa: E731
    n = 0
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        LK, LK2, LV, LV2, DK, DV = p["LK"], p["LK2"], p["LV"], p["LV2"], p["DK"], p["DV"]
        qkv = [(LK * DK, LK2 * DK), (LK * DK, LK2 * DK), (LV * DV, LV2 * DV)]
        n += _wrap_column(
            la,
            "in_proj_qkvz",
            [
                (fold("linear_attn.in_proj_qkv"), qkv, None),
                (fold("linear_attn.in_proj_z"), [(LV * DV, LV2 * DV)], None),
            ],
            dtype,
            device,
        )
        n += _wrap_column(
            la,
            "in_proj_ba",
            [
                (fold("linear_attn.in_proj_b"), [(LV, LV2)], None),
                (fold("linear_attn.in_proj_a"), [(LV, LV2)], None),
            ],
            dtype,
            device,
        )
        n += _wrap_row(
            la, "out_proj", fold("linear_attn.out_proj"), [(LV * DV, LV2 * DV)], dtype, device
        )
    else:
        sa = layer.self_attn
        H, H2, KV, KV2, D, g = p["H"], p["H2"], p["KV"], p["KV2"], p["D"], p["gate"]
        n += _wrap_column(
            sa,
            "qkv_proj",
            [
                (fold("self_attn.q_proj"), [(H * g * D, H2 * g * D)], None),
                (fold("self_attn.k_proj"), [(KV * D, KV2 * D)], (KV2, D)),
                (fold("self_attn.v_proj"), [(KV * D, KV2 * D)], (KV2, D)),
            ],
            dtype,
            device,
        )
        n += _wrap_row(sa, "o_proj", fold("self_attn.o_proj"), [(H * D, H2 * D)], dtype, device)

    mlp = layer.mlp
    e = int(config.num_experts)
    k = _wrap_column(mlp, "gate", [(fold("mlp.gate"), [(e, e)], None)], dtype, device)
    if k:
        runner = mlp.experts
        if getattr(runner, "_fse_fuse_gate", False):
            raise NotImplementedError("looped router LoRA with a fused shared-expert gate")
        runner.gate = mlp.gate
        n += k
    se = getattr(mlp, "shared_expert", None)
    if se is not None:
        i = int(config.shared_expert_intermediate_size)
        n += _wrap_column(
            se,
            "gate_up_proj",
            [
                (fold("mlp.shared_expert.gate_proj"), [(i, i)], None),
                (fold("mlp.shared_expert.up_proj"), [(i, i)], None),
            ],
            dtype,
            device,
        )
        n += _wrap_row(se, "down_proj", fold("mlp.shared_expert.down_proj"), [(i, i)], dtype, device)
    return n


# --------------------------------------------------------------------------
# Pass layers


_GDN_SHARED = (
    "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a",
    "out_proj", "conv1d", "A_log", "dt_bias", "norm",
)
_QSA_SHARED = ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rotary_emb")
_INDEXER_SHARED = ("index_qk_proj", "q_layernorm", "k_layernorm", "rotary_emb")


def _share_base(dst: nn.Module, src: nn.Module) -> None:
    """Give the pass layer ``dst`` every weight of main layer ``src``, keeping
    its own cache owners (linear_attn / self_attn / indexer and their caches)
    and its own MoE runner and shared-expert shell for the per-pass LoRAs."""
    dst.attn_hyper_connection = src.attn_hyper_connection
    dst.mlp_hyper_connection = src.mlp_hyper_connection
    dm, sm = dst.mlp, src.mlp
    dm.gate = sm.gate
    dm.experts.gate = sm.gate
    dm.shared_expert_gate = sm.shared_expert_gate
    if getattr(dm.experts, "shared_expert_gate", None) is not None:
        dm.experts.shared_expert_gate = sm.shared_expert_gate
    if getattr(sm, "shared_expert", None) is not None:
        for a in ("gate_up_proj", "down_proj", "expert_gate"):
            if hasattr(sm.shared_expert, a):
                setattr(dm.shared_expert, a, getattr(sm.shared_expert, a))
    if hasattr(src, "linear_attn"):
        for a in _GDN_SHARED:
            if hasattr(src.linear_attn, a):
                setattr(dst.linear_attn, a, getattr(src.linear_attn, a))
    else:
        for a in _QSA_SHARED:
            if hasattr(src.self_attn, a):
                setattr(dst.self_attn, a, getattr(src.self_attn, a))
        si, di = getattr(src.self_attn, "indexer", None), getattr(dst.self_attn, "indexer", None)
        if si is not None and di is not None:
            for a in _INDEXER_SHARED:
                if hasattr(si, a):
                    setattr(di, a, getattr(si, a))
    own = {id(p) for p in src.parameters()}
    left = [n for n, p in dst.named_parameters() if id(p) not in own]
    if left:
        raise RuntimeError(f"looped pass layer keeps unshared weights: {left[:8]}")


@contextmanager
def _swap(mod, name: str, value):
    old = getattr(mod, name)
    setattr(mod, name, value)
    try:
        yield
    finally:
        setattr(mod, name, old)


def _make_pass_layer(vllm_config: VllmConfig, src: nn.Module, prefix: str, layer_type: str):
    """A decoder layer for one extra pass, built so its MoE runner reuses the
    main layer's routed experts (no second copy of the experts)."""
    src_runner = src.mlp.experts

    def shared_runner(*_args, **kw):
        return type(src_runner)(
            layer_name=kw["prefix"],
            moe_config=src_runner.moe_config,
            router=src_runner.router,
            routed_experts=src_runner.routed_experts,
            enable_dbo=src_runner.enable_dbo,
            gate=kw.get("gate"),
            shared_experts=kw.get("shared_experts"),
            shared_expert_gate=kw.get("shared_expert_gate"),
            routed_input_transform=src_runner.routed_input_transform,
            routed_output_transform=src_runner.routed_output_transform,
            routed_scaling_factor=src_runner.routed_scaling_factor,
            routed_scale_mode=src_runner.routed_scale_mode,
        )

    with _swap(_qwen3_next, "FusedMoEFactory", shared_runner):
        layer = _m.Qwen4ExpDecoderLayer(vllm_config, layer_type=layer_type, prefix=prefix)
    _share_base(layer, src)
    return layer


# --------------------------------------------------------------------------
# Model


class LoopedQwen4ExpModel(_m.Qwen4ExpModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = resolve_loop_config()
        self.loop_cfg = cfg
        config = self.config
        if get_pp_group().world_size != 1:
            raise NotImplementedError("looped Flash Next needs pipeline_parallel_size 1")
        cs, ce = cfg.core_start, cfg.core_end
        if not 0 < cs < ce <= len(self.layers):
            raise ValueError(f"looped core [{cs}, {ce}) does not fit {len(self.layers)} layers")
        for pid in getattr(config, "ple_layer_ids", None) or []:
            if int(pid) - 1 >= cs:
                raise ValueError(f"PLE layer {int(pid) - 1} is not before the looped core {cs}")
        hidden, hc = int(config.hidden_size), int(config.hc_count)
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        for p in range(1, cfg.num_passes):
            tag = chr(ord("a") + p)
            layers, mixers = nn.ModuleList(), nn.ModuleList()
            for lid in range(cs, ce):
                layers.append(
                    _make_pass_layer(
                        vllm_config,
                        self.layers[lid],
                        f"{prefix}.loop_pass_{tag}.layers.{lid}",
                        config.layer_types[lid],
                    )
                )
                mixers.append(CrossPassMixer(hidden, hc, cfg.mixer_rank, eps))
            self.loop_pass_layers.append(layers)
            self.cross_pass_mixers.append(mixers)
            self.workspace_entries.append(WorkspaceEntry(hidden, hc, cfg.entry_rank, eps))
            torch.accelerator.empty_cache()
        self.register_buffer(
            "cd_omega_buf", torch.full((1,), cfg.cd_omega, dtype=torch.float32), persistent=False
        )
        self._loop_loaded = False
        logger.info(
            "Looped Flash Next: T=%d, core layers [%d, %d), %d extra layers, LoopCD %s, adapter %s",
            cfg.num_passes, cs, ce, (cfg.num_passes - 1) * (ce - cs),
            f"omega {cfg.cd_omega} ref {cfg.cd_ref} rms {cfg.cd_rms}" if cfg.cd_ops else "off",
            cfg.ckpt,
        )

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Runs after the loader processed every quantized layer: re-share
        (in case a post-load step swapped a main-layer parameter) and attach
        the adapter. Once per process."""
        if self._loop_loaded:
            return
        cfg = self.loop_cfg
        T, cs, ce = cfg.num_passes, cfg.core_start, cfg.core_end
        if T <= 1:
            self._loop_loaded = True
            return
        for pass_layers in self.loop_pass_layers:
            for i, layer in enumerate(pass_layers):
                _share_base(layer, self.layers[cs + i])
        device = self.embed_tokens.weight.device
        dtype = torch.float32 if cfg.fp32_lora else self.embed_tokens.weight.dtype
        t = _Tensors(cfg.ckpt)
        n = 0
        for p in range(1, T):
            p_idx, rem_idx = p - 1, T - 1 - p
            self.workspace_entries[p - 1].load(t, p_idx, rem_idx, cfg)
            for i in range(ce - cs):
                self.cross_pass_mixers[p - 1][i].load(t, i, p_idx, rem_idx, cfg)
                n += _attach_layer_loras(
                    self.loop_pass_layers[p - 1][i], t, f"core_steps.{i}.layer",
                    cfg, p_idx, rem_idx, self.config, dtype, device,
                )
        n_coda = min(cfg.coda_lora_layers, len(self.layers) - ce)
        for j in range(n_coda):
            n += _attach_layer_loras(
                self.layers[ce + j], t, f"coda.{j}", cfg, None, None, self.config, dtype, device
            )
        self._loop_loaded = True
        logger.info("Looped Flash Next: adapter loaded, %d LoRA targets (T=%d)", n, T)

    def _loop_cd(self, m: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """LoopCD-Hidden: m + omega * (m - ref), RMS matched to m, in FP32.
        omega is a buffer, so a live change reaches captured graphs; at 0 the
        output is m itself."""
        omega = self.cd_omega_buf
        mf = m.float()
        h = mf + omega * (mf - ref.float())
        if self.loop_cfg.cd_rms:
            eps = 1e-6
            src = torch.sqrt(torch.mean(h * h, dim=-1, keepdim=True) + eps)
            tgt = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + eps)
            h = h * (tgt / src)
        return torch.where(omega != 0, h.to(m.dtype), m)

    def _layer(self, layer, h, bo, inj, positions, input_ids, query_start_loc, ngram_context):
        return layer(
            hidden_states=h,
            prev_block_output=bo,
            prev_injection=inj,
            positions=positions,
            input_ids=input_ids,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        ngram_context: torch.Tensor | None = None,
        deepstack_input_embeds: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        cfg = self.loop_cfg
        if cfg.num_passes <= 1:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                query_start_loc,
                ngram_context,
                deepstack_input_embeds,
            )
        config = self.config
        if inputs_embeds is not None:
            h = inputs_embeds
        else:
            if input_ids is None:
                raise ValueError("input_ids or inputs_embeds is required")
            h = self.embed_input_ids(input_ids)
        if self.use_hc_sequence_parallel:
            h = sp_shard(h)
        h = h.repeat(1, config.hc_count)
        full_num_tokens = positions.shape[-1]
        args = (positions, input_ids, query_start_loc, ngram_context)
        cs, ce = cfg.core_start, cfg.core_end

        # 1. prelude, with deepstack as in the stock forward
        bo = inj = None
        for lid in range(cs):
            layer = self.layers[lid]
            h, bo, inj = self._layer(layer, h, bo, inj, *args)
            if deepstack_input_embeds is not None and lid < len(deepstack_input_embeds):
                ds = deepstack_input_embeds[f"deepstack_input_embeds_{lid}"]
                if self.use_hc_sequence_parallel:
                    ds = sp_shard(ds)
                ds = (
                    ds.unsqueeze(-2)
                    .expand(*ds.shape[:-1], config.hc_count, config.hidden_size)
                    .flatten(-2)
                )
                h = layer.mlp_hyper_connection.combine(h, bo, inj)
                bo = inj = None
                h = h + ds
        if bo is not None:
            h = self.layers[cs - 1].mlp_hyper_connection.combine(h, bo, inj)
        anchor = h

        # 2. core pass 0 on the main layers
        bo = inj = None
        for lid in range(cs, ce):
            h, bo, inj = self._layer(self.layers[lid], h, bo, inj, *args)
        m_prev = self.layers[ce - 1].mlp_hyper_connection.combine(h, bo, inj)

        # 3. passes 1 .. T-1 on the pass layers
        m0 = m_penult = m_prev
        for p in range(1, cfg.num_passes):
            m_penult = m_prev
            x = self.workspace_entries[p - 1](anchor, m_prev)
            mixers = self.cross_pass_mixers[p - 1]
            for i, layer in enumerate(self.loop_pass_layers[p - 1]):
                x = mixers[i](x, m_prev)
                x, bo_p, inj_p = self._layer(layer, x, None, None, *args)
                x = layer.mlp_hyper_connection.combine(x, bo_p, inj_p)
            m_prev = x
        if cfg.cd_ops:
            m_prev = self._loop_cd(m_prev, m0 if cfg.cd_ref == "first" else m_penult)

        # 4. coda on the main layers, then the stock final mixer
        h, bo, inj = m_prev, None, None
        for lid in range(ce, len(self.layers)):
            h, bo, inj = self._layer(self.layers[lid], h, bo, inj, *args)

        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(h, bo, inj)
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                hidden_size = config.hidden_size
                packed = torch.cat([sample_hidden_states, multi_hidden], dim=-1)
                packed = sp_all_gather(packed)[:full_num_tokens]
                sample_hidden_states, multi_hidden = packed.split(
                    [hidden_size, config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[:full_num_tokens]
        if self._mtp_hidden_buffer is not None:
            self._mtp_hidden_buffer[: multi_hidden.shape[0]].copy_(multi_hidden)
        return sample_hidden_states


class LoopedQwen4ExpForCausalLM(_m.Qwen4ExpForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        with _swap(_m, "Qwen4ExpModel", LoopedQwen4ExpModel):
            super().__init__(vllm_config=vllm_config, prefix=prefix)


class LoopedQwen4ExpForConditionalGeneration(_m.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        with _swap(_m, "Qwen4ExpForCausalLM", LoopedQwen4ExpForCausalLM):
            super().__init__(vllm_config=vllm_config, prefix=prefix)


class LoopedWorkerExtension:
    """``--worker-extension-cls vllm.models.qwen4_exp.xpu.looped.LoopedWorkerExtension``:
    with VLLM_SERVER_DEV_MODE, POST /collective_rpc
    {"method": "set_loop_cd_omega", "args": ["0.15"]} changes LoopCD omega
    on every rank without a restart (reset the prefix cache after it)."""

    def set_loop_cd_omega(self, omega: str) -> float:
        runner = self.model_runner  # type: ignore[attr-defined]
        model = runner.get_model() if hasattr(runner, "get_model") else runner.model
        val = float(omega)
        found = 0
        for m in model.modules():
            if isinstance(m, LoopedQwen4ExpModel):
                if not m.loop_cfg.cd_ops:
                    raise RuntimeError(
                        "LoopCD is not in this model: start with VLLM_LOOPED_CD_OMEGA set or T >= 3"
                    )
                m.cd_omega_buf.fill_(val)
                m.loop_cfg.cd_omega = val
                found += 1
        if not found:
            raise RuntimeError("no looped Flash Next model in this worker")
        return val


__all__ = [
    "LoopedQwen4ExpForCausalLM",
    "LoopedQwen4ExpForConditionalGeneration",
    "LoopedQwen4ExpModel",
    "LoopedWorkerExtension",
    "enabled",
]
