# 85/86：恢复与构建

精确复现使用与源码包分开的 release-artifacts、infra-images 和公共基底-runtime-967f7f4b。两台都是 Linux amd64、Docker classic overlay2。空接收机需先获取 public-base.env 固定的 NVIDIA CUDA 镜像，或通过受控介质导入它。以下在 root shell 执行，目录变量设为交付件绝对路径。

    source public-base.env
    docker pull --platform linux/amd64 "$GLM53_CUDA_BASE"
    bash "$RUNTIME_BUNDLE_DIR/restore-runtime.sh"
    bash "$RELEASE_ARTIFACT_DIR/restore-engine.sh"
    id=sha256:a6673f40e7a3e4bbdb896b9260079405dcc9c8c38824db7c4a920428a2c74df7
    tag=local/glm53-r6:kv-rust-1130-anchor2
    if docker image inspect "$tag" >/dev/null 2>&1; then test "$(docker image inspect -f '{{.Id}}' "$tag")" = "$id" || exit 1; else docker tag "$id" "$tag"; fi

配套 Docker 镜像在 infra-images/。从该目录按节点执行：

    bash load-images.sh 85   # 85：Mooncake 和 Router
    bash load-images.sh 86   # 86：只需 Mooncake（校验需带整个目录）

对照 deployed-images.tsv 的完整 ID。部署顺序和健康策略见 [部署说明](../DEPLOYMENT.md)。需要重新构建源码时，在 Linux vLLM 仓库根先运行 bash integrations/glm53flash/1p1d/build-dflash.sh --check；已准备匹配的兼容 runtime 后，以 R12_BINARY 和 STOCK_FLASHKDA_BINARY 指向 release-artifacts 中的 vllm-rs 和 flashkda-stock.so，设置 ENGINE_IMAGE 为新的测试标签，执行同一脚本不带 --check。源码构建生成的新镜像须另行验收，不要将它标成现役镜像 ID。
