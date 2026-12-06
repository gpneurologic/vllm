# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen4Exp model."""

import os
import re
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn
from transformers import Qwen4ExpConfig, Qwen4ExpTextConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateCopyFuncsByType,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5Model,
)
from vllm.model_executor.models.qwen3_next import (
    Qwen3NextAttention,
    Qwen3NextSparseMoeBlock,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    StageMissingLayer,
    WeightsMapper,
    _merge_multimodal_embeddings,
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_fuse_shared_experts,
    maybe_prefix,
)
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from ..common.hyperconnection import is_hc_sequence_parallel_enabled
from .hyperconnection import GatedResidual, HyperConnectionConfig
from .low_latency_gemm import enable_qwen4_exp_low_latency_gemm
from .ops.sequence_parallel import sp_reduce_scatter, sp_shard
from .ple_layer import Qwen4ExpPLELayer
from .qsa import Qwen4ExpQSAAttention

# Transformers v5.18 renamed `qwen_sparse_attention` to `indexed_attention`
# TODO: Delete qwen_... once Transformers 5.18.0 is the minimum required version.
logger = init_logger(__name__)
# Debug: VLLM_QWEN4_LAYER_SUMS=<min tokens> logs, for eager steps with at least that many tokens,
# sum and abs-sum of the last token's attention and MoE outputs per layer (TP rank 0), to find
# where two identical requests start to differ.
_LAYER_SUMS = int(os.environ.get("VLLM_QWEN4_LAYER_SUMS", "0") or 0)
_LS: list = []

_QSA_LAYER_TYPES = ("qwen_sparse_attention", "indexed_attention")

# Timing only (output is garbage): skip parts of every decoder layer so that a
# graph-mode decode run shows what each part costs. Comma list of
# ple, qsa, linear, moe (VLLM_QWEN4_ABLATE=moe,qsa).
_ABLATE = frozenset(
    p for p in os.environ.get("VLLM_QWEN4_ABLATE", "").split(",") if p
)
if _ABLATE:
    logger.warning("Qwen4Exp ablation (timing only, output is wrong): %s", sorted(_ABLATE))


def without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Return `None` for weights excluded from Qwen4Exp ModelOpt-FP4."""
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


def _remap_qsa_cache_scale_name(
    name: str,
    qsa_layer_ids: frozenset[int],
) -> str:
    """Map serialized main-cache scales onto the merged QSA owner.

    Regular attention keeps cache scales below its `attn` child. QSA owns
    that cache directly, so only QSA layers need the final path component
    moved to the owner's persistent `_k_scale`/`_v_scale` buffers.
    """
    scale_suffixes = {
        "k_proj.k_scale": "_k_scale",
        "k_proj.output_scale": "_k_scale",
        "attn.k_scale": "_k_scale",
        "attn._k_scale": "_k_scale",
        "k_scale": "_k_scale",
        "_k_scale": "_k_scale",
        "v_proj.v_scale": "_v_scale",
        "v_proj.output_scale": "_v_scale",
        "attn.v_scale": "_v_scale",
        "attn._v_scale": "_v_scale",
        "v_scale": "_v_scale",
        "_v_scale": "_v_scale",
    }
    for layer_id in qsa_layer_ids:
        marker = f"layers.{layer_id}.self_attn."
        marker_start = name.find(marker)
        if marker_start < 0 or (marker_start > 0 and name[marker_start - 1] != "."):
            continue
        suffix = name[marker_start + len(marker) :]
        mapped_suffix = scale_suffixes.get(suffix)
        if mapped_suffix is not None:
            return f"{name[: marker_start + len(marker)]}{mapped_suffix}"
    return name


_QWEN4_EXP_IGNORED_MISSING_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

# The checkpoint stores these projections separately; runtime packs each group
# into adjacent logical shards of a MergedColumnParallelLinear.
_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)



_HYBRID_FP8_BLOCK = 128


def _dequantize_hybrid_block_fp8(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterable[tuple[str, torch.Tensor]]:
    """Turn block-FP8 linears of a hybrid INT4 checkpoint into BF16 at load.

    Hybrid AutoRound checkpoints (INT4 experts, block-FP8 attention and shared
    expert linears) describe the FP8 layers as 16-bit float, so they are built
    unquantized here. Pair each `<name>.weight` stored as FP8 with its
    `<name>.weight_scale_inv` and hand the BF16 product to the normal loader.
    """
    pending_w: dict[str, torch.Tensor] = {}
    pending_s: dict[str, torch.Tensor] = {}

    def dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        out_f, in_f = w.shape
        s = scale.to(torch.float32)
        s = s.repeat_interleave(_HYBRID_FP8_BLOCK, 0)[:out_f]
        s = s.repeat_interleave(_HYBRID_FP8_BLOCK, 1)[:, :in_f]
        return (w.to(torch.float32) * s).to(torch.bfloat16)

    for name, w in weights:
        if name.endswith(".weight_scale_inv"):
            base = name[: -len("_scale_inv")]
            if base in pending_w:
                yield base, dequant(pending_w.pop(base), w)
            else:
                pending_s[base] = w
        elif name.endswith(".weight") and w.dtype == torch.float8_e4m3fn:
            if name in pending_s:
                yield name, dequant(w, pending_s.pop(name))
            else:
                pending_w[name] = w
        else:
            yield name, w
    if pending_w or pending_s:
        raise ValueError(
            "Unpaired block-FP8 tensors in hybrid checkpoint: "
            f"{sorted(pending_w)[:3]} {sorted(pending_s)[:3]}"
        )


def _maybe_lm_head_fp8(model: nn.Module) -> None:
    """VLLM_XPU_LM_HEAD_FP8=1: the target lm_head in FP8 weight-only (per-row
    scale, oneDNN fp8_gemm_w8a16). Halves its reads; changes logits slightly."""
    import os

    if os.environ.get("VLLM_XPU_LM_HEAD_FP8", "0") == "1":
        from vllm.model_executor.layers.quantization.xpu_fp8_weight_only import (
            convert_lm_head_fp8,
        )

        convert_lm_head_fp8(model)


class _VisionInt8DequantMethod:
    """INT8 weight-only for the vision encoder's linears. XPU has no INT8 weight GEMM, so each
    call expands the layer's codes to BF16 just before the matmul (a few MB, freed right after):
    the weights stay at one byte per parameter, and the result matches what was scored offline
    (codes * float32 scales, rounded once to BF16)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        pass

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        w = layer.weight
        n, k = w.shape
        g = layer.int8_group
        wd = (w.view(n, k // g, g).float() * layer.weight_scale.unsqueeze(-1)).view(n, k).to(x.dtype)
        return torch.nn.functional.linear(x, wd, bias)


def _vision_owner() -> int | None:
    """VLLM_QWEN4_VISION_OWNER=<TP rank>: only that rank keeps and runs the vision encoder; it
    encodes every image and broadcasts the image tokens to the other ranks (which free their
    copy). Needs --mm-encoder-tp-mode data (full, unsplit encoder layers) and, for now, the INT8
    encoder (VLLM_QWEN4_VISION_INT8). Pair with VLLM_XPU_EP_SPLIT so the owner holds fewer
    experts and all cards stay even."""
    v = os.environ.get("VLLM_QWEN4_VISION_OWNER", "").strip()
    return int(v) if v.isdigit() else None


def _maybe_vision_int8(model: nn.Module) -> None:
    """VLLM_QWEN4_VISION_INT8=<dir>: the vision encoder's linears in INT8 weight-only, from
    AutoRound codes + per-group scales in <dir>/<module>.q.pt (made by ~/visiontest/
    vis_autoround.py with BITS=8; measured 3.5-4.4% relative error on the encoder output vs
    2.5-4.2% for BF16, 8.5-9.1% for FP8). Halves the encoder's memory: 0.84 -> ~0.42 GiB per GPU
    (the encoder is replicated on every GPU: 16 heads do not split over TP3)."""
    d = os.environ.get("VLLM_QWEN4_VISION_INT8")
    visual = getattr(model, "visual", None)
    if not d or not isinstance(visual, nn.Module) or next(visual.parameters(), None) is None:
        return
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    n = saved = 0
    missing = []
    for name, mod in visual.named_modules():
        if not (isinstance(mod, LinearBase) and isinstance(mod.quant_method, UnquantizedLinearMethod)
                and getattr(mod, "weight", None) is not None and mod.weight.dim() == 2):
            continue
        f = os.path.join(d, f"{name}.q.pt")
        if not os.path.exists(f):
            missing.append(name)
            continue
        q = torch.load(f, map_location="cpu")
        codes, scales, g = q["codes"], q["scales"].float(), int(q["group"])
        if tuple(codes.shape) != tuple(mod.weight.shape) or codes.shape[1] % g:
            raise ValueError(f"vision INT8 {name}: codes {tuple(codes.shape)} (group {g}) "
                             f"vs weight {tuple(mod.weight.shape)}")
        dev = mod.weight.device
        saved += mod.weight.numel() * mod.weight.element_size() - codes.numel() - scales.numel() * 4
        mod.weight = nn.Parameter(codes.to(dev), requires_grad=False)
        mod.weight_scale = nn.Parameter(scales.to(dev), requires_grad=False)
        mod.int8_group = g
        mod.quant_method = _VisionInt8DequantMethod()
        n += 1
    owner = _vision_owner()
    if owner is not None:
        from vllm.distributed import get_tensor_model_parallel_rank

        if get_tensor_model_parallel_rank() != owner:
            freed = 0
            for mod in visual.modules():
                if isinstance(getattr(mod, "quant_method", None), _VisionInt8DequantMethod):
                    freed += mod.weight.numel() * mod.weight.element_size()
                    freed += mod.weight_scale.numel() * mod.weight_scale.element_size()
                    mod.weight = nn.Parameter(mod.weight.new_empty(0), requires_grad=False)
                    mod.weight_scale = nn.Parameter(mod.weight_scale.new_empty(0), requires_grad=False)
            saved += freed
            logger.info("Vision encoder lives on TP rank %d: freed this rank's INT8 copy (%.0f MiB)",
                        owner, freed / 2**20)
    torch.accelerator.empty_cache()
    logger.info("Vision encoder: %d linears in INT8 weight-only from %s (%.0f MiB saved)",
                n, d, saved / 2**20)
    if missing:
        logger.warning("Vision encoder: no INT8 file for %d linears, kept as is: %s",
                       len(missing), ", ".join(missing[:6]))


def _maybe_hc_fp8(model: nn.Module) -> None:
    """VLLM_QWEN4_HC_FP8=1: the hyper-connection mix linears in FP8 weight-only
    (per-row scale, oneDNN fp8_gemm_w8a16). They are replicated on every TP rank
    and bf16 in the checkpoint: ~1.26 GB read per decode step on every card."""
    if os.environ.get("VLLM_QWEN4_HC_FP8", "0") != "1":
        return
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization.xpu_fp8_weight_only import (
        convert_layer_fp8,
    )

    n = saved = 0
    for name, mod in model.named_modules():
        if (
            "hyper_connection" in name
            and isinstance(mod, LinearBase)
            and isinstance(mod.quant_method, UnquantizedLinearMethod)
            and getattr(mod, "weight", None) is not None
            and mod.weight.dim() == 2
            and mod.weight.dtype in (torch.float16, torch.bfloat16)
        ):
            saved += convert_layer_fp8(mod)
            n += 1
    torch.accelerator.empty_cache()
    logger.info(
        "Hyper-connection linears: %d converted to FP8 weight-only (%.0f MiB saved)",
        n,
        saved / 2**20,
    )


def _dequantize_gptq_lm_head(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    group_size: int,
    keep: bool,
) -> Iterable[tuple[str, torch.Tensor]]:
    """Turn a GPTQ-packed `lm_head` into a BF16 `lm_head.weight` at load.

    Hybrid checkpoints quantize the output head without flagging it in the
    quantization config, so it is built unquantized here. The bit width is read
    from the packing ratio of `qzeros`. With `keep=False` (this rank has no
    head) the tensors are dropped.
    """
    parts: dict[str, torch.Tensor] = {}
    for name, w in weights:
        if not name.startswith("lm_head.") or name == "lm_head.weight":
            yield name, w
            continue
        parts[name.removeprefix("lm_head.")] = w
    if not parts or not keep:
        return
    qweight, qzeros, scales = parts["qweight"], parts["qzeros"], parts["scales"]
    out_f = scales.shape[1]
    per_word = out_f // qzeros.shape[1]
    bits = 32 // per_word
    mask = (1 << bits) - 1
    in_f = qweight.shape[0] * per_word
    shifts = torch.arange(per_word, dtype=torch.int32) * bits
    zeros = ((qzeros.unsqueeze(-1) >> shifts) & mask).reshape(qzeros.shape[0], -1)
    if bool((zeros == (1 << (bits - 1)) - 1).all()):
        zeros = zeros + 1  # legacy AutoGPTQ packing stores zero - 1
    g_idx = parts.get("g_idx")
    weight = torch.empty(out_f, in_f, dtype=torch.bfloat16)
    rows_per_step = group_size // per_word
    for start in range(0, qweight.shape[0], rows_per_step):
        packed = qweight[start : start + rows_per_step]
        ints = ((packed.unsqueeze(1) >> shifts.view(1, -1, 1)) & mask).reshape(
            -1, out_f
        )
        col0 = start * per_word
        if g_idx is not None:
            groups = g_idx[col0 : col0 + ints.shape[0]].long()
            z, sc = zeros[groups], scales[groups].float()
        else:
            group = col0 // group_size
            z, sc = zeros[group], scales[group].float()
        weight[:, col0 : col0 + ints.shape[0]] = (
            ((ints - z).float() * sc).t().to(torch.bfloat16)
        )
    yield "lm_head.weight", weight


def is_fp8_quant_config(quant_config: QuantizationConfig | None) -> bool:
    return type(quant_config).__name__ in ("Fp8Config", "DeepseekV4FP8Config")


# Linears a hybrid AutoRound checkpoint stores as block FP8 (`weight` in
# FP8-e4m3 plus one `weight_scale_inv` per 128x128 block), by runtime name.
_HYBRID_FP8_LINEAR_RE = re.compile(
    r"(?:^|\.)layers\.\d+\.(?:self_attn\.(?:qkv_proj|o_proj)"
    r"|linear_attn\.(?:in_proj_qkvz|out_proj)"
    r"|mlp\.shared_expert\.[a-z_]+)$"
)


class HybridBlockFp8Mixin:
    """Serve the block-FP8 linears of a hybrid INT4 checkpoint as FP8.

    The checkpoint's own config excludes those layers from GPTQ, which would
    build them unquantized. This returns the block-FP8 linear method for them
    and defers to the wrapped config for everything else.
    """

    _hybrid_fp8_config: QuantizationConfig

    def get_quant_method(self, layer: nn.Module, prefix: str):
        from vllm.model_executor.layers.linear import LinearBase
        from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod

        if isinstance(layer, LinearBase) and _HYBRID_FP8_LINEAR_RE.search(prefix):
            from .int4_dense import int4_from_fp8_method, wants_int4

            if wants_int4(prefix):
                return int4_from_fp8_method(Fp8LinearMethod, self._hybrid_fp8_config)
            return Fp8LinearMethod(self._hybrid_fp8_config)
        return super().get_quant_method(layer, prefix)  # type: ignore[misc]


def _hybrid_gptq_config_cls() -> type:
    from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig

    global _HybridAutoGPTQConfig
    if _HybridAutoGPTQConfig is None:

        class HybridAutoGPTQConfig(HybridBlockFp8Mixin, AutoGPTQConfig):
            pass

        _HybridAutoGPTQConfig = HybridAutoGPTQConfig
    return _HybridAutoGPTQConfig


_HybridAutoGPTQConfig: type | None = None


def enable_hybrid_block_fp8(vllm_config: VllmConfig) -> bool:
    """Replace the quant config with one serving native block FP8 for a hybrid checkpoint.

    Returns whether the FP8 linears are served natively. Set
    `VLLM_QWEN4_EXP_HYBRID_FP8=bf16` to convert them to BF16 at load instead.
    """
    quant_config = vllm_config.quant_config
    if isinstance(quant_config, HybridBlockFp8Mixin):
        return True
    if quant_config is None or quant_config.get_name() != "auto_gptq":
        return False
    if os.environ.get("VLLM_QWEN4_EXP_HYBRID_FP8", "native") == "bf16":
        return False
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.transformers_utils.config import get_safetensors_params_metadata

    model_config = vllm_config.model_config
    metadata = get_safetensors_params_metadata(
        model_config.model, revision=model_config.revision
    )
    if not any(
        name.endswith(".weight_scale_inv")
        and ".layers." in name
        and not name.startswith("mtp.")
        for name in metadata
    ):
        return False
    hybrid_cls = _hybrid_gptq_config_cls()
    hybrid_config = hybrid_cls.__new__(hybrid_cls)
    hybrid_config.__dict__.update(quant_config.__dict__)
    hybrid_config._hybrid_fp8_config = Fp8Config(
        weight_block_size=[_HYBRID_FP8_BLOCK, _HYBRID_FP8_BLOCK]
    )
    vllm_config.quant_config = hybrid_config
    logger.info("Hybrid checkpoint: serving block-FP8 linears natively")
    return True


class Qwen4ExpSparseMoeBlock(Qwen3NextSparseMoeBlock):
    """Qwen3Next MoE with Qwen4Exp HC validation."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, reduce_results=reduce_results
        )
        if self.replicate_shared_expert and not self.is_sequence_parallel:
            # Reduce routed outputs before adding replicated shared outputs.
            # SP then slices the result to avoid summing shared outputs again via RS.
            self.experts.moe_config.skip_final_all_reduce = False
        config = vllm_config.model_config.hf_text_config
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)


class Qwen4ExpDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.layer_type = layer_type
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.layer_idx = extract_layer_index(prefix)
        self.use_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.ple: Qwen4ExpPLELayer | None = None
        ple_layer_ids = config.ple_layer_ids
        if (self.layer_idx + 1) in ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(ple_layer_ids))
            ple_dense_layer_id_map = {
                abs_id: idx for idx, abs_id in enumerate(ple_layer_ids_sorted)
            }
            ple_dense_layer_id = ple_dense_layer_id_map[self.layer_idx + 1]
            self.ple = Qwen4ExpPLELayer(
                config,
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                ple_dense_layer_id=ple_dense_layer_id,
                prefix=f"{prefix}.ple",
                use_sequence_parallel=self.use_hc_sequence_parallel,
            )

        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=f"{prefix}.linear_attn",
                gqa_interleaved_layout=False,
                reduce_results=not self.use_hc_sequence_parallel,
            )
        elif layer_type in _QSA_LAYER_TYPES:
            use_qsa = getattr(config, "indexer_n_heads", None) is not None
            if not use_qsa:
                self.self_attn = Qwen3NextAttention(
                    config,
                    model_config=vllm_config.model_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
            else:
                self.self_attn = Qwen4ExpQSAAttention(
                    vllm_config=vllm_config,
                    config=config,
                    layer_id=self.layer_idx,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    reduce_results=not self.use_hc_sequence_parallel,
                )
        else:
            raise ValueError(f"Invalid layer_type {layer_type}")

        self.mlp = Qwen4ExpSparseMoeBlock(
            vllm_config=vllm_config,
            prefix=f"{prefix}.mlp",
            reduce_results=not self.use_hc_sequence_parallel,
        )

        hc_config = HyperConnectionConfig(
            hc_count=config.hc_count,
            hidden_size=config.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor | None,
        prev_injection: torch.Tensor | None,
        positions: torch.Tensor,
        *,
        input_ids: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_hc = self.attn_hyper_connection
        if self.ple is not None and "ple" not in _ABLATE:
            # PLE adds directly to the multi-stream state, so pending HC state
            # must be materialized before the addition.
            if prev_block_output is not None and prev_injection is not None:
                hidden_states = attn_hc.combine(
                    hidden_states, prev_block_output, prev_injection
                )
                prev_block_output = prev_injection = None

            if input_ids is None or query_start_loc is None or ngram_context is None:
                raise RuntimeError("PLE inputs were not prepared")
            hidden_states = self.ple(
                hidden_states,
                input_ids,
                query_start_loc,
                ngram_context,
            )

        # Fuse a pending combine with this HC module's mix when possible.
        if prev_block_output is not None and prev_injection is not None:
            hidden_states, block_input, injection = attn_hc.combine_and_mix(
                hidden_states, prev_block_output, prev_injection
            )
        else:
            hidden_states, block_input, injection = attn_hc.mix(hidden_states)

        if self.use_hc_sequence_parallel:
            # Positions retain the full token axis for both text and MRoPE inputs.
            block_input = sp_all_gather(block_input)[: positions.shape[-1]]
        if _LAYER_SUMS and self.layer_idx <= 1:
            self._lsums_in = block_input[-positions.shape[-1]:].detach().clone() if False else block_input.detach().clone()
        if self.layer_type == "linear_attention":
            if "linear" in _ABLATE:
                attn_out = torch.zeros_like(block_input)
            else:
                attn_out = self.linear_attn(hidden_states=block_input)
        elif self.layer_type in _QSA_LAYER_TYPES and "qsa" in _ABLATE:
            attn_out = torch.zeros_like(block_input)
        elif self.layer_type in _QSA_LAYER_TYPES:
            attn_out = self.self_attn(
                hidden_states=block_input,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        mlp_hc = self.mlp_hyper_connection
        if self.use_hc_sequence_parallel:
            attn_out = sp_reduce_scatter(attn_out)
        hidden_states, block_input, injection = mlp_hc.combine_and_mix(
            hidden_states, attn_out, injection
        )
        if "moe" in _ABLATE:
            mlp_out = torch.zeros_like(block_input)
        elif self.use_sequence_parallel:
            # MoE consumes local tokens and returns complete local outputs.
            mlp_out = self.mlp(block_input, already_sequence_parallel=True)
        else:
            if self.use_hc_sequence_parallel:
                block_input = sp_all_gather(block_input)[: positions.shape[-1]]
            mlp_out = self.mlp(block_input)
            if self.use_hc_sequence_parallel:
                assert isinstance(self.mlp, Qwen4ExpSparseMoeBlock)
                reduce_output = self.mlp.experts.moe_config.skip_final_all_reduce
                # Only sum partial outputs. Reduced outputs already include all ranks.
                mlp_out = (
                    sp_reduce_scatter(mlp_out) if reduce_output else sp_shard(mlp_out)
                )
        if (_LAYER_SUMS and positions.shape[-1] >= _LAYER_SUMS
                and not torch.xpu.is_current_stream_capturing()):
            a = attn_out[-1].float()
            m = mlp_out[-1].float()
            _LS.append((self.layer_idx, self.layer_type[:3], a.sum().item(), a.abs().sum().item(),
                        m.sum().item(), m.abs().sum().item()))
            if self.layer_idx <= 1:
                bi = self._lsums_in
                _LS.append((self.layer_idx, "IN", float(bi.float().sum()), float(bi.float().abs().sum()),
                            float(bi.float().pow(2).sum()), float(bi.float().abs().max())))
        return hidden_states, mlp_out, injection


class Qwen4ExpMixtureOfExperts(MixtureOfExperts):
    """Expose Qwen4Exp routed experts through vLLM's EPLB protocol."""

    def set_moe_parameters(self, layers: Iterable[nn.Module]) -> None:
        self.moe_layers = []
        self.moe_mlp_layers = []
        example_moe = None
        for layer in layers:
            if isinstance(layer, Qwen4ExpDecoderLayer) and isinstance(
                layer.mlp, Qwen4ExpSparseMoeBlock
            ):
                example_moe = layer.mlp
                self.moe_mlp_layers.append(layer.mlp)
                self.moe_layers.append(layer.mlp.experts)

        self.num_moe_layers = len(self.moe_layers)
        if example_moe is None:
            self.num_expert_groups = 0
            self.num_shared_experts = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_redundant_experts = 0
            return

        self.num_expert_groups = 1
        self.num_shared_experts = example_moe.n_shared_experts
        self.num_logical_experts = example_moe.n_logical_experts
        self.num_physical_experts = example_moe.n_physical_experts
        self.num_local_physical_experts = example_moe.n_local_physical_experts
        self.num_routed_experts = example_moe.n_routed_experts
        self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_physical_experts = num_physical_experts
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "query_start_loc": 0,
        "ngram_context": 0,
        "deepstack_input_embeds": 0,
    }
)
class Qwen4ExpModel(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        enable_hybrid_block_fp8(vllm_config)
        self.quant_config = vllm_config.quant_config
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        # MoE SP also enables HC SP, while HC SP can be enabled independently.
        self.use_hc_sequence_parallel = is_hc_sequence_parallel_enabled(vllm_config)
        self.vocab_size = config.vocab_size
        self._qsa_layer_ids = frozenset(
            layer_idx
            for layer_idx, layer_type in enumerate(config.layer_types)
            if layer_type in _QSA_LAYER_TYPES
            and getattr(config, "indexer_n_heads", None) is not None
        )
        self.embed_tokens: VocabParallelEmbedding | PPMissingLayer
        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> Qwen4ExpDecoderLayer:
            layer_idx = extract_layer_index(prefix)
            return Qwen4ExpDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[layer_idx],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            Qwen4ExpSparseMoeBlock,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        intermediate_size = config.hidden_size * config.hc_count
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], intermediate_size
        )

        self.hyper_connection_mixer: GatedResidual | None
        if get_pp_group().is_last_rank:
            hc_config = HyperConnectionConfig(
                hc_count=config.hc_count,
                hidden_size=config.hidden_size,
                params_dtype=torch.bfloat16,
                hc_lowrank=config.hc_lowrank,
                rms_norm_eps=config.rms_norm_eps,
                hc_per_branch_norm=True,
            )
            self.hyper_connection_mixer = GatedResidual(
                hc_config,
                use_combine=False,
                prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
            )
        else:
            self.hyper_connection_mixer = None

        spec_config = vllm_config.speculative_config
        # MTP HC multi-stream outputs: when speculative method=="mtp" and the
        # model uses HC with hc_count>1, retain the pre-final-mixer multi-stream
        # hidden state [T, hc_count*H] so the MTP drafter can feed a real
        # multi-stream backbone hidden on its first step (scheme A). Derived
        # purely from config (NOT node identity) so P/D nodes stay consistent.
        needs_mtp_hidden = (
            spec_config is not None
            and getattr(spec_config, "method", None) == "mtp"
            and get_pp_group().is_last_rank
        )
        if needs_mtp_hidden:
            self._mtp_hidden_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                config.hc_count * config.hidden_size,
                dtype=vllm_config.model_config.dtype,
            )
        else:
            self._mtp_hidden_buffer = None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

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
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                if input_ids is None:
                    raise ValueError("input_ids or inputs_embeds is required")
                hidden_states = self.embed_input_ids(input_ids)
            if self.use_hc_sequence_parallel:
                # The MoE padding mask stays unsharded: under torch.compile its
                # update would land only after the graph has run.
                hidden_states = sp_shard(hidden_states)
            # Expand only the local token rows when SP is enabled.
            hidden_states = hidden_states.repeat(1, self.config.hc_count)
        else:
            if intermediate_tensors is None:
                raise ValueError("pipeline stage requires intermediate tensors")
            hidden_states = intermediate_tensors["hidden_states"]

        full_num_tokens = positions.shape[-1]
        block_output = None
        injection = None
        last_layer = None
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            last_layer = layer
            hidden_states, block_output, injection = layer(
                hidden_states=hidden_states,
                prev_block_output=block_output,
                prev_injection=injection,
                positions=positions,
                input_ids=input_ids,
                query_start_loc=query_start_loc,
                ngram_context=ngram_context,
            )
            if deepstack_input_embeds is not None and layer_idx < len(
                deepstack_input_embeds
            ):
                deepstack_embed = deepstack_input_embeds[
                    f"deepstack_input_embeds_{layer_idx}"
                ]
                if self.use_hc_sequence_parallel:
                    deepstack_embed = sp_shard(deepstack_embed)
                deepstack_embed = (
                    deepstack_embed.unsqueeze(-2)
                    .expand(
                        *deepstack_embed.shape[:-1],
                        self.config.hc_count,
                        self.config.hidden_size,
                    )
                    .flatten(-2)
                )
                # Deepstack is an external addition to the materialized
                # multi-stream state and therefore terminates delayed combine.
                hidden_states = layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
                block_output = None
                injection = None
                hidden_states = hidden_states + deepstack_embed

        if not get_pp_group().is_last_rank:
            # PP transports one tensor, not the delayed HC tuple. Materialize
            # with the HC module that produced the pending injection.
            if last_layer is not None and block_output is not None:
                hidden_states = last_layer.mlp_hyper_connection.combine(
                    hidden_states, block_output, injection
                )
            return IntermediateTensors({"hidden_states": hidden_states})

        if _LS:
            from vllm.distributed import get_tensor_model_parallel_rank
            if get_tensor_model_parallel_rank() == 0:
                logger.info("LSUMS tokens %d last pos %d: %s", positions.shape[-1],
                            int(positions.reshape(-1)[-1]),
                            " ".join(f"{i}{t}:{a:.6g}/{aa:.6g}|{m:.6g}/{ma:.6g}"
                                     for i, t, a, aa, m, ma in _LS))
            _LS.clear()
        # The final mixer consumes the last pending combine and returns both
        # the sampled single stream and the materialized multi-stream state.
        final_mixer = self.hyper_connection_mixer
        assert final_mixer is not None
        multi_hidden, sample_hidden_states, _ = final_mixer.combine_and_mix(
            hidden_states, block_output, injection
        )
        if self.use_hc_sequence_parallel:
            if self._mtp_hidden_buffer is not None:
                # Gather LM-head and MTP states together when both are needed.
                hidden_size = self.config.hidden_size
                packed_hidden_states = torch.cat(
                    [sample_hidden_states, multi_hidden], dim=-1
                )
                packed_hidden_states = sp_all_gather(packed_hidden_states)[
                    :full_num_tokens
                ]
                sample_hidden_states, multi_hidden = packed_hidden_states.split(
                    [hidden_size, self.config.hc_count * hidden_size], dim=-1
                )
                sample_hidden_states = sample_hidden_states.contiguous()
            else:
                sample_hidden_states = sp_all_gather(sample_hidden_states)[
                    :full_num_tokens
                ]
        if self._mtp_hidden_buffer is not None:
            # Capture the pre-final-mixer multi-stream hidden state
            # [T, hc_count*H] for the MTP drafter (zero extra compute:
            # this tensor is needed by the final mixer regardless).
            num_tokens = multi_hidden.shape[0]
            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
        return sample_hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not is_fp8_quant_config(self.quant_config) and not isinstance(
            self.quant_config, HybridBlockFp8Mixin
        ):
            weights = _dequantize_hybrid_block_fp8(weights)
        weights = (
            (
                _remap_qsa_cache_scale_name(name, self._qsa_layer_ids),
                weight,
            )
            for name, weight in weights
        )
        weights = maybe_fuse_shared_experts(
            weights,
            fused_shared_expert_layers=self.fused_shared_expert_layers,
            n_routed_experts=getattr(self.config, "num_experts", 0) or 0,
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        # Non-persistent PLE state rebuilt in __init__; skip any ckpt
        # column for them.
        skip_substrs = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={substr: None for substr in skip_substrs}
        )
        # The final HC mixer only exists on the last PP rank; earlier ranks
        # must drop its checkpoint weights instead of failing to place them.
        ignore_prefixes = (
            None
            if self.hyper_connection_mixer is not None
            else ["hyper_connection_mixer."]
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_prefixes=ignore_prefixes,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(
            weights,
            mapper=mapper,
        )
        return loaded


class Qwen4ExpForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsHCSP,
    SupportsLoRA,
    SupportsMRoPE,
    SupportsPP,
    Qwen4ExpMixtureOfExperts,
    IsHybrid,
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={"model.language_model.": "model."}
    )
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.scheduler_config = vllm_config.scheduler_config
        self.model = Qwen4ExpModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head: ParallelLMHead | PPMissingLayer
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.set_moe_parameters(self.model.layers)
        enable_qwen4_exp_low_latency_gemm(self, self.model_config.dtype)

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @classmethod
    def get_ple_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, ...]:
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_ple_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int]]:
        hf_config = vllm_config.model_config.hf_text_config
        conv_kernel_size = hf_config.ple_conv_kernel_size
        short_conv_dilation = hf_config.ngram_size
        conv_state_len = (conv_kernel_size - 1) * short_conv_dilation
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        hc_count = hf_config.hc_count
        hc_hidden_size = hf_config.hidden_size * hc_count
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=hc_hidden_size,
            conv_kernel=conv_state_len + 1,
            num_spec=num_spec,
        )

    @classmethod
    def get_gdn_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_gdn_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_text_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.gated_delta_net_state_shape(
            tp_size,
            hf_config.linear_num_key_heads,
            hf_config.linear_num_value_heads,
            hf_config.linear_key_head_dim,
            hf_config.linear_value_head_dim,
            hf_config.linear_conv_kernel_dim,
            num_spec,
        )

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return cls.get_gdn_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return cls.get_gdn_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        copy_funcs_by_type = {
            MambaAttentionBackendEnum.GDN_ATTN: cls.get_mamba_state_copy_func(),
            MambaAttentionBackendEnum.SHORT_CONV: (
                MambaStateCopyFuncCalculator.short_conv_state_copy_func()
            ),
        }
        missing_types = mamba_types - copy_funcs_by_type.keys()
        assert not missing_types, f"missing state copy funcs for {missing_types}"
        return {
            mamba_type: copy_funcs_by_type[mamba_type] for mamba_type in mamba_types
        }

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        """Return all MambaSpecs for this model (GDN layers + PLE layer).

        The PLE layer uses a separate short_conv MambaSpec whose page_size_bytes
        may exceed the GDN spec; callers should take the maximum.
        """
        return (
            MambaSpec(
                shapes=cls.get_gdn_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_gdn_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
            ),
            MambaSpec(
                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),
                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),
                block_size=-1,
                tp_replicated=True,
            ),
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.model._mtp_hidden_buffer

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.unsqueeze(0).expand(3, -1), 0

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        lm_head = getattr(self, "lm_head", None)
        if not hasattr(lm_head, "qweight"):
            weights = _dequantize_gptq_lm_head(
                weights,
                group_size=getattr(self.quant_config, "group_size", 128),
                keep=lm_head is not None,
            )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        # Inside Qwen4ExpForConditionalGeneration the parent converts once, after ALL weights:
        # with the vision encoder loaded, the checkpoint's language-model weights are not one
        # contiguous run, so this load_weights is called several times, and converting here
        # (FP8 lm_head / hyper-connections) broke the later calls (bf16 into fp8 parameters).
        if not getattr(self, "_defer_weight_conversions", False):
            _maybe_lm_head_fp8(self)
            _maybe_hc_fp8(self)
            _maybe_vision_int8(self)
        return loaded



def _expert_digest(model: nn.Module) -> None:
    """Debug (VLLM_QWEN4_EXPERT_DIGEST=1): per-layer digest of the loaded routed-expert
    parameters (byte sums per local expert, position-weighted), to compare loaders."""
    import re as _re

    per_layer: dict[int, int] = {}
    pi = 0
    for name, p in model.named_parameters():
        if ".experts." not in name or p.dim() < 2:
            continue
        m = _re.search(r"layers\.(\d+)\.", name)
        layer = int(m.group(1)) if m else -1
        pi += 1
        d = per_layer.get(layer, 0)
        for e in range(p.shape[0]):
            v = int(p.data[e].contiguous().view(torch.uint8).sum(dtype=torch.int64))
            d = (d + v * (e + 1) * pi) % (1 << 61)
        per_layer[layer] = d
    logger.info("EXPERT DIGEST %s", " ".join(f"{k}:{v:x}" for k, v in sorted(per_layer.items())))


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen4ExpProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen4ExpForConditionalGeneration(
    Qwen3_5ForConditionalGeneration,
    HasInnerState,
    SupportsHCSP,
    Qwen4ExpMixtureOfExperts,
):
    """Qwen3-VL vision tower backed by the Qwen4Exp language model."""

    requires_raw_input_tokens = True

    packed_modules_mapping = Qwen3_5ForConditionalGeneration.packed_modules_mapping | {
        "kv_proj": ["key_proj", "value_proj"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    @staticmethod
    def get_model_state_cls():
        from .model_state import Qwen4ExpModelState

        return Qwen4ExpModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        config: Qwen4ExpConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.multimodal_config
        if multimodal_config is None:
            raise ValueError(
                "Qwen4ExpForConditionalGeneration requires multimodal_config"
            )

        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = multimodal_config
        self.language_model_only = multimodal_config.language_model_only
        if self.language_model_only:
            self.use_data_parallel = False
            self.is_multimodal_pruning_enabled = False
            self.video_pruning_method = None
            self.video_pruning_rate = 0.0
            self._tokenizer = None
            self.visual = StageMissingLayer("vision_tower")
            self._tower_model_names = []
        else:
            self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
            self._init_video_pruning(multimodal_config)
            self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)

            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.visual = Qwen3_VisionTransformer(
                    config.vision_config,
                    norm_eps=config.text_config.rms_norm_eps,
                    quant_config=quant_config,
                    input_norm=build_mm_input_norm(self.model_config),
                    prefix=maybe_prefix(prefix, "visual"),
                )

        self.use_deepstack = (
            not self.language_model_only
            and bool(config.vision_config.deepstack_visual_indexes)
            and not isinstance(self.visual, StageMissingLayer)
        )
        self.deepstack_num_level = (
            len(config.vision_config.deepstack_visual_indexes)
            if self.use_deepstack
            else 0
        )
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = Qwen4ExpForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )
        # weight conversions run once in this class's load_weights, after every weight
        self.language_model._defer_weight_conversions = True

        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )
        if not get_pp_group().is_first_rank and hasattr(
            config.vision_config, "deepstack_visual_indexes"
        ):
            assert self.language_model.model.start_layer >= len(
                config.vision_config.deepstack_visual_indexes
            ), (
                "start_layer should be greater than or equal to "
                "len(deepstack_visual_indexes)"
            )
        self.set_moe_parameters(self.language_model.model.layers)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        if self.language_model_only:
            raise ValueError(
                "Qwen4Exp language_model_only does not accept multimodal embeddings"
            )

        is_multimodal = _require_is_multimodal(is_multimodal)
        if self.use_deepstack:
            deepstack_input_embeds, multimodal_embeddings = (
                self._compute_deepstack_embeds(
                    inputs_embeds=inputs_embeds,
                    multimodal_embeddings=multimodal_embeddings,
                    is_multimodal=is_multimodal,
                )
            )
        else:
            deepstack_input_embeds = None

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
        if deepstack_input_embeds is not None:
            self._set_deepstack_input_embeds(deepstack_input_embeds)
        return inputs_embeds

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if intermediate_tensors is not None:
            inputs_embeds = None
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            deepstack_input_embeds = self._get_deepstack_input_embeds(
                inputs_embeds.size(0)
            )
        else:
            deepstack_input_embeds = None

        hidden_states = self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            query_start_loc=kwargs.get("query_start_loc"),
            ngram_context=kwargs.get("ngram_context"),
            deepstack_input_embeds=deepstack_input_embeds,
        )
        if inputs_embeds is not None and get_pp_group().is_first_rank:
            self._clear_deepstack_input_embeds(inputs_embeds.size(0))
        return hidden_states

    def _process_image_input(self, image_input):
        """With VLLM_QWEN4_VISION_OWNER: the owner rank encodes all images; the image tokens
        (total x out_hidden_size, bf16) are broadcast to the other TP ranks, which know the
        size from the image grids. All ranks run the same steps, so they meet here together."""
        owner = _vision_owner()
        if owner is None or image_input["type"] == "image_embeds":
            return super()._process_image_input(image_input)
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        grid_thw = image_input["image_grid_thw"]
        merge = self.visual.spatial_merge_size
        sizes = (grid_thw.prod(-1) // merge // merge).tolist()
        pixel_values = image_input["pixel_values"]
        if tp.rank_in_group == owner:
            emb = self.visual(pixel_values, grid_thw=grid_thw).contiguous()
        else:
            emb = torch.empty((int(sum(sizes)), self.visual.out_hidden_size),
                              dtype=self.visual.dtype, device=pixel_values.device)
        emb = tp.broadcast(emb, src=owner)
        return emb.split(sizes)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        """With P2P expert loading the routed experts come from p2p_experts, not the iterator."""
        if getattr(self, "_p2p_experts", None) is None:
            from vllm.models.qwen4_exp.xpu import p2p_experts

            self._p2p_experts = p2p_experts.enabled()
        if self._p2p_experts:
            from vllm.models.qwen4_exp.xpu.p2p_experts import is_p2p_expert

            return is_p2p_expert(name)
        return False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if getattr(self, "_p2p_experts", None) is None:
            from vllm.models.qwen4_exp.xpu import p2p_experts

            self._p2p_experts = p2p_experts.enabled()
        if self._p2p_experts:
            import itertools

            from vllm.config import get_current_vllm_config
            from vllm.models.qwen4_exp.xpu.p2p_experts import p2p_expert_weights

            weights = itertools.chain(weights, p2p_expert_weights(
                self, get_current_vllm_config().model_config.model))
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        lm_head = getattr(self.language_model, "lm_head", None)
        if not hasattr(lm_head, "qweight"):
            weights = _dequantize_gptq_lm_head(
                weights,
                group_size=getattr(
                    getattr(self.language_model, "quant_config", None), "group_size", 128
                ),
                keep=lm_head is not None,
            )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        if os.environ.get("VLLM_QWEN4_EXPERT_DIGEST") == "1":
            _expert_digest(self)
        _maybe_lm_head_fp8(self)
        _maybe_hc_fp8(self)
        _maybe_vision_int8(self)
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[torch.dtype, torch.dtype]:
        return Qwen4ExpForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls,
        vllm_config: VllmConfig,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        return Qwen4ExpForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(
        cls,
        mamba_types: set[MambaAttentionBackendEnum],
    ) -> MambaStateCopyFuncsByType:
        return Qwen4ExpForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_specs_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[MambaSpec, ...]:
        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMixtureOfExperts",
    "Qwen4ExpModel",
    "Qwen4ExpSparseMoeBlock",
]
