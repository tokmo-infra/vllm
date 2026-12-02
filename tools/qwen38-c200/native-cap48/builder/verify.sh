#!/usr/bin/env bash
set -euo pipefail
if compgen -G '/dev/nvidia*' >/dev/null || compgen -G '/dev/dri/render*' >/dev/null; then
    echo 'Unexpected GPU devices; refusing CPU-only build preflight.' >&2
    exit 1
fi
[[ ${NVIDIA_VISIBLE_DEVICES:-} == void && ${CUDA_VISIBLE_DEVICES-unset} == '' ]]
echo 'DEVICE_GATE=CPU_ONLY'
export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 MAX_JOBS=2
cd "$(mktemp -d)"
export UV_CACHE_DIR="$PWD/uvcache"
trap 'find "$PWD" -depth -mindepth 1 -delete && rmdir "$PWD"' EXIT
wheel=/opt/qwen38-wheels/flashinfer_python-0.7.5+1658f0bf-py3-none-any.whl
sha256sum --strict -c <<SUMS
3c27bded09bd877807207b62db8186a0a9a359d10311ab6e2c885f9b418c9f41  $(command -v nvdisasm)
2472cb319b28ebc3d81e946f25db761f3013d0138e2d74b32879a514eef3cdab  $wheel
SUMS
nvcc --version | tee nvcc.version
ptxas --version
cuobjdump --version | tee cuobjdump.version
nvdisasm --version | tee nvdisasm.version
grep -F 'V13.0.88' nvcc.version
grep -F 'V13.0.85' cuobjdump.version
grep -F 'V13.0.85' nvdisasm.version
sha256sum "$(command -v nvcc)" "$(command -v ptxas)" "$(command -v cuobjdump)"
c++ -dumpfullversion
ninja --version
uv --version
ldd "$(command -v nvdisasm)" | tee nvdisasm.ldd
if grep -q 'not found' nvdisasm.ldd; then exit 1; fi
readelf -d "$CUDA_HOME/lib64/libcudart.so" | grep SONAME
uv venv --offline --no-managed-python --system-site-packages --python /usr/bin/python3.12 .venv
.venv/bin/python -B - <<'PY'
import importlib.metadata as md
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

import torch
from torch.utils.cpp_extension import CUDA_HOME

assert sys.version_info[:2] == (3, 12)
assert torch.__version__ == "2.14.0+cu130"
assert torch.version.cuda == "13.0"
assert torch.compiled_with_cxx11_abi()
assert CUDA_HOME == "/usr/local/cuda"
assert torch.empty((4,), dtype=torch.float8_e4m3fn, device="cpu").element_size() == 1
print(f"Python={sys.version.split()[0]} Torch={torch.__version__} CXX11_ABI=1 CUDA_HOME={CUDA_HOME}", flush=True)
expected = {
    "flashinfer-python": "0.7.5+1658f0bf",
    "nvidia-cuda-runtime": "13.0.96",
    "nvidia-nccl-cu13": "2.31.2",
}
for name, version in expected.items():
    observed = md.version(name)
    assert observed == version, (name, observed, version)
    print(f"{name}={observed}", flush=True)
flashinfer = md.distribution("flashinfer-python")
info = json.loads(flashinfer.read_text("direct_url.json"))
archive = info["archive_info"]
recorded = archive.get("hashes", {}).get("sha256") or archive.get("hash", "").removeprefix("sha256=")
wheel = Path("/opt/qwen38-wheels/flashinfer_python-0.7.5+1658f0bf-py3-none-any.whl")
assert unquote(info["url"]) == unquote(wheel.as_uri()), info
assert recorded in ("", "2472cb319b28ebc3d81e946f25db761f3013d0138e2d74b32879a514eef3cdab"), info
with ZipFile(wheel) as z:
    entry = "flashinfer/__init__.py"
    assert flashinfer.locate_file(entry).read_bytes() == z.read(entry)
print(f"Installed FlashInfer direct_url={info}", flush=True)
target = Path(torch.__file__).parent / "lib/libtorch_cuda.so"
links = subprocess.check_output(["ldd", str(target)], text=True)
print(links, end="", flush=True)
assert "not found" not in links
for library in ("libnccl.so.2", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"):
    assert library in links, library
PY
cat > probe.cu <<'CU'
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
extern "C" __global__ void cap48_builder_fp8_probe(const float* in, __nv_fp8_e4m3* out) {
    *out = __nv_fp8_e4m3(*in);
}
CU
# Emit bytes for disassembly only. Never load or launch the cubin.
nvcc -std=c++20 -gencode arch=compute_120a,code=sm_120a --cubin probe.cu -o probe.cubin
cuobjdump --dump-resource-usage probe.cubin | tee resources.txt
grep -F 'Function cap48_builder_fp8_probe' resources.txt
nvdisasm probe.cubin > probe.sass
head -20 probe.sass
grep -im 1 -E 'sm_?120' probe.sass
grep -m 1 -F 'cap48_builder_fp8_probe' probe.sass
echo 'CAP48_BUILDER_PREFLIGHT=PASS'
