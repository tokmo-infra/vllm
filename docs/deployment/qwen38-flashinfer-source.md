# Qwen3.8 Flash：从源码构建 FlashInfer wheel

Qwen NVFP4 QSA 使用 FlashInfer
[1658f0bf02b65fe9a71862286f6da546d0fce890](https://github.com/flashinfer-ai/flashinfer/commit/1658f0bf02b65fe9a71862286f6da546d0fce890)，
产物是 flashinfer_python-0.7.5+1658f0bf-py3-none-any.whl。
这是 **Python 接口与 JIT 源码包**；这一步可以在无 GPU 的构建机上做，
CUDA 运行环境和 kernel JIT 由实际部署环境提供。部署验证建议沿用 Linux amd64、CUDA 13。

## 1. 检出源码并构建

需要 Bash、Git、uv、Python 3.12、unzip 和 sha256sum。在空的工作目录执行：

~~~bash
set -euo pipefail
fi_ref=1658f0bf02b65fe9a71862286f6da546d0fce890
git init flashinfer-src
cd flashinfer-src
git remote add origin https://github.com/flashinfer-ai/flashinfer.git
git fetch --depth 1 --no-tags origin "$fi_ref"
git checkout --detach "$fi_ref"
test "$(git rev-parse HEAD)" = "$fi_ref"
git submodule update --init --recursive --depth 1 --jobs 4
git submodule status --recursive

uv venv --python 3.12 .venv
env -u FLASHINFER_DEV_RELEASE_SUFFIX \
  FLASHINFER_LOCAL_VERSION=1658f0bf \
  BUILD_NIXL_EP=0 BUILD_NCCL_EP=0 FLASHINFER_BUILD_NO_PIP=1 \
  FLASHINFER_WHEEL_EXCLUDE_EXPERIMENTAL_SOURCES=0 \
  uv build --wheel --python .venv/bin/python --out-dir dist .
~~~

[该版本的构建后端](https://github.com/flashinfer-ai/flashinfer/blob/1658f0bf02b65fe9a71862286f6da546d0fce890/build_backend.py)
从 Git 读取完整提交号，把它写入 wheel 内的 _build_meta.py。请从 Git checkout 直接打包；
GitHub 自动生成的源码压缩包缺少 Git 元数据和 submodule 内容。三个 build 开关只关闭
此次打包的可选 EP/编译依赖安装钩子。保留实验源码是有意的：Qwen 的 Cake QSA 路径
需要 wheel 中的 CUDA 源码，不能用裁去这些文件的精简 wheel 替换。

## 2. 检查 wheel

~~~bash
wheel="$PWD/dist/flashinfer_python-0.7.5+1658f0bf-py3-none-any.whl"
meta=$(unzip -p "$wheel" flashinfer/_build_meta.py)
grep -Fx '__version__ = "0.7.5+1658f0bf"' <<< "$meta"
grep -Fx "__git_commit__ = \"$fi_ref\"" <<< "$meta"
unzip -Z1 "$wheel" | awk '
  $0 == "flashinfer/experimental/cake_qsa_nvfp4/build.json" { manifest = 1 }
  /^flashinfer\/experimental\/cake_qsa_nvfp4\/csrc\/.*\.cu$/ { sources = 1 }
  END { exit !(manifest && sources) }
'
sha256sum "$wheel"
~~~

用 uv 0.13.6 / CPython 3.12.16 做过无 GPU 构建：文件名、完整提交号、NVFP4 KV
写入入口、QSA 读取入口和 Cake QSA 的 14 份 CUDA 源码均已确认；这不是 GPU 验收。
本次构建的 SHA-256 与实测包不同，即使文件名和提交完全相同。精确复现实验时，
[角色底座 build.sh](../../tools/qwen38-c200/build.sh) 和
[CAP48 builder 校验](../../tools/qwen38-c200/native-cap48/builder/verify.sh) 仍要求实测包的 SHA-256：

    2472cb319b28ebc3d81e946f25db761f3013d0138e2d74b32879a514eef3cdab

SHA 一致时，可把该 wheel 交给[镜像构建入口](../../tools/qwen38-c200/README.md)。SHA 不同时，
精确复现请按 [4P+8D 文档](qwen38-4p8d-c170.md) 从已停止的保留容器提取原包。
如果要验证新制品，请记录新 SHA-256，在独立 CUDA 13 环境和新的 FlashInfer JIT 缓存中
验证 NVFP4 KV 写入、Cake QSA 读取和 P→D 交接，再记录结果；历史校验值继续保留。
