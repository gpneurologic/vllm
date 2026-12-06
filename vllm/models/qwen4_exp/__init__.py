# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp model package."""

from typing import TYPE_CHECKING, Any

from .common.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionBase,
    HyperConnectionConfig,
)

if TYPE_CHECKING:
    from .nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )
    from .nvidia.mtp import Qwen4ExpMTP


def __getattr__(name: str) -> Any:
    if name in {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpMTP",
    }:
        from vllm.platforms import current_platform

        if current_platform.is_tpu():
            raise NotImplementedError(
                "Qwen4Exp currently supports CUDA, ROCm and XPU only"
            )
        if current_platform.is_xpu():
            from .xpu.model import (  # type: ignore[assignment]
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .xpu.mtp import Qwen4ExpMTP  # type: ignore[assignment]
            import os

            if os.environ.get("VLLM_LOOPED_CKPT", "").strip():
                # The looped (recurrent-depth) model with that adapter, see
                # xpu/looped.py. Unset: the stock classes, nothing else imported.
                from .xpu import looped

                Qwen4ExpForCausalLM = looped.LoopedQwen4ExpForCausalLM  # type: ignore[misc]
                Qwen4ExpForConditionalGeneration = (  # type: ignore[misc]
                    looped.LoopedQwen4ExpForConditionalGeneration
                )
        elif current_platform.is_rocm():
            from .amd.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .amd.mtp import Qwen4ExpMTP
        else:
            from .nvidia.model import (
                Qwen4ExpForCausalLM,
                Qwen4ExpForConditionalGeneration,
            )
            from .nvidia.mtp import Qwen4ExpMTP

        return {
            "Qwen4ExpForCausalLM": Qwen4ExpForCausalLM,
            "Qwen4ExpForConditionalGeneration": (Qwen4ExpForConditionalGeneration),
            "Qwen4ExpMTP": Qwen4ExpMTP,
        }[name]
    raise AttributeError(name)


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionBase",
    "HyperConnectionConfig",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpMTP",
]
