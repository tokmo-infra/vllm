#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
[[ $# == 1 && ! -e $1 && ! -L $1 ]]
mkdir "$1"
out=$(realpath "$1")
cd -- "$(dirname -- "$0")"
grep '  kernel/' native.sha256 | sha256sum --strict -c -
if compgen -G '/dev/nvidia*' >/dev/null; then
    echo 'Build without GPU devices' >&2; exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
unset DG_SM120_FP4_MEGA_MOE_SO_NVFP4
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export MAX_JOBS=2 DG_SM120_MEGA_MOE_BUILD_DIR="$work/torch-ext"
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export NVCC_APPEND_FLAGS=--ptxas-options=-v
export UV_OFFLINE=1 UV_CACHE_DIR="$work/uv" PYTHONNOUSERSITE=1
nvcc --version | grep -F 'V13.0.88'
c++ --version | head -1
ninja --version
uv venv --offline --no-managed-python --system-site-packages --python /usr/bin/python3.12 "$work/.venv"
"$work/.venv/bin/python" -B build_native.py "$out"
"$work/.venv/bin/python" -B build_native.py --verify "$out" native.sha256
chmod 0444 "$out/"{artifact-pins.json,native.so,sm120_fp4.py}
