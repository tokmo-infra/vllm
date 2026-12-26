#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
out=${1:?provide an empty staging directory}
binary=${2:?provide the Linux vllm-rs binary}
mkdir -p "$out"
[[ -z $(ls -A "$out") && -s "$binary" ]]
out=$(cd "$out" && pwd)
mkdir -p "$out/vllm"
cp "$binary" "$out/vllm/vllm-rs"
cd "$(git rev-parse --show-toplevel)"
revision=$(git rev-parse HEAD)
mkdir "$out/ds1214"
git archive "$revision:tools/ds1214" -- '*.patch' experts.json install.sh build_selected.sh sel.cu check_selected.py ds1214_jit.py cake_mxfp8_quant.py launch.py entrypoint.py prefill.json decode.json Dockerfile | tar -xf - -C "$out/ds1214"
mv "$out/ds1214/Dockerfile" "$out/Dockerfile"
git archive "$revision" -- 'vllm/*.py' | tar -xf - -C "$out"
printf 'DS1214 source (committed files only): %s\n' "$revision"
