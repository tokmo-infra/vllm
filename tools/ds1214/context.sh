#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${1:?provide an empty staging directory}
mkdir -p "$out"
[[ -z $(ls -A "$out") ]]
mkdir "$out/ds1214"
cp tools/ds1214/{*.patch,experts.json,install.sh,ds1214_jit.py,cake_mxfp8_quant.py} "$out/ds1214/"
cp tools/ds1214/Dockerfile "$out/"
git diff --name-only --diff-filter=AM 62ff14d72015883b4718576dce9025cb34f6223a HEAD -- vllm/ | while read -r path; do
    mkdir -p "$out/$(dirname "$path")"
    git show "HEAD:$path" > "$out/$path"
done
cp "${2:?provide the Linux vllm-rs binary}" "$out/vllm/vllm-rs"
