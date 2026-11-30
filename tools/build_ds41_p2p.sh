#!/bin/bash
# Build the Level Zero helper behind vllm/models/deepseek_v41/xpu/p2p.py (NVMe -> VRAM P2P).
# Needs oneAPI icpx (same major as the SYCL runtime vLLM ships, 2026.1) and the Level Zero
# headers + loader (ZE_INC / ZE_LIB, e.g. copied from the vllm-xpu image's
# /usr/include/level_zero and /usr/lib/x86_64-linux-gnu/libze_loader.so).
#   tools/build_ds41_p2p.sh [output.so]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../csrc/xpu/ds41_p2p.cpp"
out="${1:-$here/../vllm/models/deepseek_v41/xpu/_ds41_p2p.so}"
if ! command -v icpx >/dev/null 2>&1; then
  set +u
  source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
  set -u
fi
icpx -fsycl -O2 -std=c++17 -fPIC -shared ${ZE_INC:+-I"$ZE_INC"} "$src" \
  ${ZE_LIB:+-L"$ZE_LIB"} -lze_loader -o "$out"
echo "built $out"
