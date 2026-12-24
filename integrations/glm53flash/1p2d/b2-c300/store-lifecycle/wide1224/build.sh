#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run inside the native image build. No model, device or network required.
set -eu
cd /opt
compile() {
    /usr/local/cuda/bin/nvcc -O3 -std=c++17 --shared -Xcompiler=-fPIC \
        -gencode=arch=compute_120a,code=sm_120a \
        -DFLASHINFER_NVFP4_VECTOR_WEIGHTS=1 -DMOE3_UP_WARPS=8 -DMOE3_DOWN_WARPS=8 \
        -I/usr/local/lib/python3.14/dist-packages/vllm/_glm53_nvfp4/include "$@"
}
compile glm53-c300/local_sm120.cu -o glm53-c300/local_sm120.so
compile glm53-c300/replica_sm120.cu -o glm53-c300/replica_sm120.so
for layout in linear packet; do
    compile -Xptxas=-v "moelab/${layout}_local_sm120.cu" \
        "moelab/${layout}_replica_sm120.cu" moelab/packet.cu -o "moelab/$layout.so"
done
compile -Xptxas=-v wide-moe/packet_local_sm120.cu wide-moe/packet_replica_sm120.cu \
    wide-moe/pack.cu -o wide-moe/wide.so

python3 -B - <<'PY'
import ctypes

for path, symbols in {
    'glm53-c300/local_sm120.so': ['run_local'],
    'glm53-c300/replica_sm120.so': ['run_replica_v1'],
    'moelab/linear.so': ['ml_local', 'ml_replica', 'pack_ep8'],
    'moelab/packet.so': ['ml_local', 'ml_replica', 'pack_ep8'],
    'wide-moe/wide.so': ['wide_local', 'wide_replica', 'wide_pack'],
}.items():
    lib = ctypes.CDLL('/opt/' + path)
    for symbol in symbols:
        getattr(lib, symbol)
PY
