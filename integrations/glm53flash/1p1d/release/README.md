# 85/86 · 精确镜像导入与源码构建

运行配置见 [1P1D 部署](../DEPLOYMENT.md)。精确导入还原当前 Docker 镜像；源码重建记录新镜像 ID、单独验收。

## 公共基底与精确镜像导入

Linux amd64、Docker classic overlay2。Mac 归档的 `公共基底-runtime-967f7f4b/` 与 `GLM5.3-Flash-NVFP4-1P1D-FULL-SOURCE/` 并列；后一目录的 `release-artifacts/image-delta.tar` 单独保存，源码 ZIP 无需重复携带镜像。以下命令在仓库根执行：

```bash
source integrations/glm53flash/1p1d/release/public-base.env
RUNTIME_BUNDLE_DIR=/path/to/公共基底-runtime-967f7f4b
RELEASE_ARTIFACT_DIR=/path/to/release-artifacts
image=local/glm53-r6:peer-recovery-rust-1130
id=sha256:1eeb92c9ef57918180a9eb3d84e77717b80d1527d9f15923cacf7cf9aca1d6f8
docker pull --platform linux/amd64 "$GLM53_CUDA_BASE"
bash "$RUNTIME_BUNDLE_DIR/restore-runtime.sh"
test "$(docker image inspect -f '{{.Id}}' "$GLM53_COMPAT_BASE_TAG")" = "$GLM53_COMPAT_BASE_ID"
(cd "$RELEASE_ARTIFACT_DIR" && sha256sum --strict -c SHA256SUMS)
docker image load -i "$RELEASE_ARTIFACT_DIR/image-delta.tar"
if docker image inspect "$image" >/dev/null 2>&1; then
  test "$(docker image inspect -f '{{.Id}}' "$image")" = "$id"
else
  docker image tag "$id" "$image"
fi
test "$(docker image inspect -f '{{.Id}} {{.Os}}/{{.Architecture}}' "$image")" = "$id linux/amd64"
```

增量已核对 60 层父链、12 个新层的 DiffID 和目标镜像配置。接收机实际导入待复验；已有该 ID 的节点直接使用原镜像。公共 NVIDIA CUDA 只是底层，精确恢复同时依赖归档的兼容 runtime 与引擎增量。

## 源码构建

在 6000D Linux amd64 上执行。底层配方固定在 `c774fd95e83d284b1538dbb6a56d2e9c78487fd8`，从公共 PyTorch CUDA 13 构建镜像取得工具链，构建底层 vLLM、FlashInfer 0.7.1、Mooncake 和 Router。已有匹配的兼容 runtime 可跳过底层编译，使用其标签和 ID。

```bash
recipe=/var/cache/glm53-build/recipe
git clone --no-checkout https://github.com/tokmo-infra/vllm.git "$recipe"
git -C "$recipe" checkout --detach c774fd95e83d284b1538dbb6a56d2e9c78487fd8
uv venv --python 3.12 "$recipe/.venv"
runtime_image=local/glm53flash-nvfp4kv:source-rebuild-1p1d
(cd "$recipe" && PATH="$recipe/.venv/bin:$PATH" BUILD_PARENT=/var/cache/glm53-build \
  ENGINE_IMAGE="$runtime_image" bash integrations/glm53flash/1p2d/build/build-all.sh source)
runtime_id=$(docker image inspect -f '{{.Id}}' "$runtime_image")
```

应用层从本发布的 vLLM 源码目录执行。`R12_BINARY` 指向归档的 `vllm-rs`，也可在准备 Rust/Cargo 1.95.0、CMake 4.4.5、protoc 30.2 和 Cargo.lock 依赖后，用 `release/build-rust.sh` 源码编译。入口核对现场 Rust 和原装 FlashKDA 的 SHA；构建产物如果不同，先分开验收。TileLang 0.1.12 在引擎预热或首次运行对应算子时按需编译。

```bash
p=integrations/glm53flash/1p1d
bash "$p/build-dflash.sh" --check
BASE_IMAGE="$runtime_image" BASE_CONFIG_ID="$runtime_id" \
  R12_BINARY=/path/to/release-artifacts/vllm-rs \
  STOCK_FLASHKDA_BINARY=/path/to/release-artifacts/flashkda-stock.so \
  ENGINE_IMAGE=local/glm53-r6:source-rebuild bash "$p/build-dflash.sh"
for role in p d; do
  docker run --rm --pull=never --runtime=runc --network none \
    -e NVIDIA_VISIBLE_DEVICES=void -e "GLM53_ROLE=$role" \
    local/glm53-r6:source-rebuild --verify
done
```

部署重建版本时，两台同时覆盖 `ENGINE_IMAGE` 和 `ENGINE_IMAGE_ID`。配套 Router/Mooncake 现有制品见 `deployed-images.tsv`；源码路径为 `integrations/glm53flash/1p2d/router/`、`integrations/glm53flash/patches/`，Mac 包另含相应源码目录。

`live-{p,d}-python.sha256` 记录现场两个角色的 Python 文件；每个角色 2,665 个受控 Python 文件均逐项匹配，P 角色差异由 `prefill.patch` 保留。Rust 编译输入按 `rust-r12-source.sha256` 核对，二进制按 `binaries.tsv` 核对。全源码构建和另一台机器导入不是本次实测成绩。
