#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail
root=/opt/ds1214
site=/usr/local/lib/python3.14/dist-packages
fi="$site/flashinfer"
cd "$root"
[[ -f "$fi/data/csrc/megamoe/megamoe_sm120_mxfp4.cu" ]]
for part in nosync sparse_mla cake mqa_stripe; do
    patch -d "$site" -p1 --batch --forward --fuzz=0 < "$part.patch"
done
cp cake_mxfp8_quant.py "$site/flashinfer/moe_ep/backends/mega/kernel/sm120/mxfp4_mxfp8_bf16_cake/"
cp ds1214_jit.py "$fi/"
mkdir target
cp "$fi/data/csrc/megamoe/"megamoe_sm120_{mxfp4,gin_session}.cu target/
cp "$fi/data/include/flashinfer/megamoe/sm120_mxfp4_mega_moe.cuh" target/
patch -d target -p1 --batch --forward --fuzz=0 < target.patch
for part in draft medium large; do
    mkdir "$part"
    cp target/{megamoe_sm120_mxfp4.cu,sm120_mxfp4_mega_moe.cuh} "$part/"
    patch -d "$part" -p1 --batch --forward --fuzz=0 < "$part.patch"
done
bash "$root/build_selected.sh" "$site/vllm"
chmod 755 "$site/vllm/vllm-rs"
vllm-rs --help >/dev/null
