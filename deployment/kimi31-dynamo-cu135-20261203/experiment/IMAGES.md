# 固定镜像与 Mooncake 握手覆盖文件

引擎继续使用与 DS 一致的官方 cu135 nightly，只在容器启动时安装 `patches/mooncake-handoff/` 的 Python 文件覆盖。无需编译 Rust/CUDA 或构建新镜像。KDA session_latest 保持撤销，MooncakeStore 使用官方默认策略。

```text
vllm/vllm-openai:cu135-nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84@sha256:12e5e121e7f8a2cc036001c2d651328b8c49c64db3458f1ee05dd6c151cbfc58
```

基础镜像 Docker image ID 为 `sha256:a86b02fd42b62d1ebc1804f96e276b3b46999addba44b615ec083548cd7ee2d9`。manifest digest 与 image ID 是不同对象；注册表回执位于 `reference/image-selection-20261203/`。构建元数据为 CUDA 13.5、Python 3.14、Torch `2.16.0.dev20261116+cu135`、Mooncake 0.3.14；两台容器内依赖已验证，见 validation/image-runtime-92.json 和 image-runtime-93.json。

## 源码与应用方式

仓库：[tokmo-infra/vllm](https://github.com/tokmo-infra/vllm/tree/experiment/b300-kimi31-dynamo-cu135-20261203)。分支 `experiment/b300-kimi31-dynamo-cu135-20261203`，握手补丁提交 `234b9dd637c67fad338c280f4ae4d80da305b386`。

运行源码等于基础提交 `1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84` 加该提交的 Mooncake connector 文件；不包含 session_latest 改动。`manifest.json` 保存基础文件和覆盖文件 SHA256。engine-entrypoint 创建 system-site-packages venv 后，用同一 Python 安装覆盖文件，然后启动 vllm-rs；修改仅发生在引擎容器可写层。重复启动只验证已安装内容，遇到不匹配的基础文件会停止，避免覆盖其他版本。

启动脚本仍固定基础 image ID 并检查 revision 标签，另带覆盖文件 SHA256 标签；现存容器的参数或标签不同则拒绝复用。替换整个实验包后按 COMMANDS.md 启动，不能只复制 P/D 两个脚本。

```bash
docker pull --platform linux/amd64 vllm/vllm-openai:cu135-nightly-1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84@sha256:12e5e121e7f8a2cc036001c2d651328b8c49c64db3458f1ee05dd6c151cbfc58
```

## 控制面与 Store

Dynamo frontend、两个 native sidecar、etcd 使用同一官方镜像，以 CPU 模式运行，不安装引擎握手覆盖文件。Store Master 和 92/93 owners 沿用生产 image ID。

Dynamo 离线 wheel 固定 `1.8.0.dev20261202`，ai-dynamo / ai-dynamo-runtime 摘要为 `0779e4f926ea08df0df33db6982eda06fbc1be6e0e57f8378ef8eb1ad49e30fd` / `20cff1e47e05e781d91acc644b81b4b5b485d0bae664455780be944f6dfa13da`。etcd 3.5.21 摘要为 `75510f25ad5de09e368fba1aef0d3a4ee963567cb2a2ee6db125ada8244b0e07`。安装继续使用 `--no-deps --no-index --require-hashes`。

CPU-only 容器预检和真实启动均应用同一覆盖文件。镜像、GPU RDMA、gRPC 端到端、工具与 SSE 已验收；性能测试与模型服务已按用户要求停止，对比结果见 validation/performance-comparison-20261203/performance.md。当前 wheel 的 URL、发布时间与 SHA256 见 reference/dynamo-wheel-lock.json。旧 DS wheel 锁保留为历史参考，不用于当前安装。
