#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Sourced by engine-entrypoint.sh and the optional image preflight.
set -euo pipefail
[[ "${VLLM_ENABLE_CUDA_COMPATIBILITY:-}" == 1 ]] || {
  echo 'VLLM_ENABLE_CUDA_COMPATIBILITY must be 1 for this cu135 experiment' >&2
  exit 1
}
[[ -e /usr/local/cuda/compat/libcuda.so.1 ]] || {
  echo 'Image-provided CUDA compatibility library missing' >&2
  exit 1
}
# This must precede the first Python process: our custom Docker entrypoint
# bypasses the image's normal CUDA compatibility setup.
export LD_LIBRARY_PATH="/usr/local/cuda/compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
TRITON_PTXAS_BLACKWELL_PATH=$(python3 -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(next(iter(find_spec("triton").submodule_search_locations))) / "backends/nvidia/bin/ptxas-blackwell")')
export TRITON_PTXAS_BLACKWELL_PATH
[[ -x "$TRITON_PTXAS_BLACKWELL_PATH" ]] || {
  echo "Bundled Blackwell ptxas is not executable: $TRITON_PTXAS_BLACKWELL_PATH" >&2
  exit 1
}
