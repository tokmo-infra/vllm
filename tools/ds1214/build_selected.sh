#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

layers=${1:?usage: build_selected.sh /path/to/installed/vllm}/model_executor/layers
src=$(dirname "${BASH_SOURCE[0]}")/sel.cu
[[ -f "$layers/ds1214_select.py" ]] || {
    echo "Install ds1214_select.py in $layers before building the R1 kernel" >&2
    exit 1
}
"${NVCC:-nvcc}" -O3 -arch=sm_120a --shared -Xcompiler -fPIC "$src" \
    -o "$layers/ds1214_selected.so"
