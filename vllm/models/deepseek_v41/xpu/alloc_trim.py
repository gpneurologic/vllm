# SPDX-License-Identifier: Apache-2.0
"""Return the caching allocator's unused blocks to the driver during long prefills.

A long prompt is prefilled in fixed-size chunks, and several per-chunk buffers
(indexer logits, gathered KV) grow with the context read so far. Each chunk asks
for slightly larger blocks than the last, so the cached blocks of the previous
chunk cannot be reused: on rank 0 the reserved pool grew ~0.2 GiB per 1024-token
chunk while allocated memory stayed flat, until the driver ran out at ~59k
tokens (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY, or GPU page faults when the
driver's own allocations failed). Expandable segments would avoid this but
crash oneCCL's transport.

At the start of each prefill-sized step, torch.xpu.empty_cache() releases the
unused blocks when they exceed 0.25 GiB and the driver reports less than
VLLM_DS41_TRIM_FREE_GB (default 1.0) free, or when they exceed
VLLM_DS41_TRIM_CACHE_GB (default 0 = no such limit). VLLM_DS41_TRIM=0 turns
it off. Trimming whenever more than 1 GiB was unused made the driver move
buffers to system memory on prompt-logprob requests (large temporary logits
freed and re-allocated every step) until the container ran out of host RAM.
Launchers should also set PYTORCH_ALLOC_CONF=roundup_power2_divisions:8,
which rounds allocation sizes so the growing buffers keep reusing blocks
(reserved memory then stays flat to ~70k tokens) and the trim rarely runs. Graph pools are private and not affected; the
check is skipped while capturing.

A card that is full at rest turns this into a leak (deepseek-v41-full, 2026-12-05): with ~2 GiB
free, the trim ran at every prefill step, and each ~1.5 GiB of activations it freed and the next
step re-allocated stayed in host RAM (the driver's GTT, ~2 GB per long prompt per card, never
returned) until the OOM killer stopped the workers. That preset runs with VLLM_DS41_TRIM=0 and
fewer expert slots, so the untrimmed prefill peak fits in VRAM. VLLM_DS41_MEMLOG=1 logs the pool
at every prefill-sized step.
"""
from __future__ import annotations

import os

import torch

_ON = os.environ.get("VLLM_DS41_TRIM", "1") == "1"
_LIMIT = float(os.environ.get("VLLM_DS41_TRIM_CACHE_GB", "0")) * 2**30
_LOW_FREE = float(os.environ.get("VLLM_DS41_TRIM_FREE_GB", "1.0")) * 2**30
_MIN_UNUSED = 0.25 * 2**30
_MIN_TOKENS = 256
# VLLM_DS41_MEMLOG=1: one line per prefill-sized step with the caching allocator's reserved and
# allocated memory, the driver's free VRAM and whether the trim ran (2026-12-05, host RAM growth
# hunt: does torch's pool grow, or something outside it?).
_MEMLOG = os.environ.get("VLLM_DS41_MEMLOG", "0") == "1"


def _memlog(num_tokens: int, trimmed: bool) -> None:
    import logging
    g = 2**30
    r, a = torch.xpu.memory_reserved(), torch.xpu.memory_allocated()
    free, total = torch.xpu.mem_get_info()
    st = torch.xpu.memory_stats()
    logging.getLogger("vllm").info(
        "memlog: %d tokens, reserved %.2f GiB, allocated %.2f GiB, peak allocated %.2f GiB, "
        "driver free %.2f of %.2f GiB, trimmed %d, alloc retries %d, device frees %d",
        num_tokens, r / g, a / g, st.get("allocated_bytes.all.peak", 0) / g, free / g, total / g,
        int(trimmed), st.get("num_alloc_retries", -1), st.get("num_device_free", -1))


def maybe_trim(num_tokens: int) -> None:
    if (not _ON and not _MEMLOG) or num_tokens < _MIN_TOKENS or torch.xpu.is_current_stream_capturing():
        return
    unused = torch.xpu.memory_reserved() - torch.xpu.memory_allocated()
    trimmed = False
    if _ON and (_LIMIT > 0 and unused > _LIMIT) or _ON and (
            unused > _MIN_UNUSED and torch.xpu.mem_get_info()[0] < _LOW_FREE):
        # Finish queued work first: an asynchronous copy still reading a cached
        # block that empty_cache hands back to the driver faults on the copy engine.
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        trimmed = True
    if _MEMLOG:
        _memlog(num_tokens, trimmed)
