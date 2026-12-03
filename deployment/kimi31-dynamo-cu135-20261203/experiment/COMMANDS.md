# 1P1D 实验检查与启动

以下为后续部署命令，本次没有执行远程部署。仅使用 92/93 两台、16 张 GPU；先安排它们的 GPU、RAM 和 SSD 资源，脚本不会自动停止现有服务。

## 本地检查

在实验目录执行：

```bash
python3 -B ops/validate_static.py
bash prefill-92.sh --dry-run
bash decode-93.sh --dry-run
bash router.sh --dry-run
```

角色脚本默认 dry-run；`--check` 只检查前置条件；`--execute` 准备目录并启动。改配置后运行 `python3 -B ops/generate_launch.py` 和 `python3 -B ops/seal_package.py`，不要直接改生成的脚本。

## 镜像和安装

按 IMAGES.md 预置固定官方 cu135 镜像到 92/93，模型与 CPU 控制面复用它；同时准备原 Store image。将整个实验包（包含 wheels、bin）安装到两台的同一路径：

```text
/data2/bench/eng-xinhao/vllm-pd/kimi3.1/experiment-b300-1p1d-dynamo-20261203
```

进入目录后运行 `sha256sum --quiet -c SHA256SUMS`。所有启动命令禁止自动 pull。保存模型镜像 inspect 回执；运行下列 CPU-only 容器检查，不会加载模型或分配 GPU：

```bash
# 在 92 上
python3 -B ops/check_image_runtime.py 92 --execute
# 在 93 上
python3 -B ops/check_image_runtime.py 93 --execute
```

该检查先校验并安装与启动相同的 Mooncake 覆盖文件，再检查 native CLI、引擎参数、TP8/DCP8 Mooncake scheduler 初始化/握手、依赖 import 和 Dynamo CLI；不覆盖实际 RDMA/gRPC 数据传输。

## 启动 1P1D

在 92 启动 Master 和 etcd：

```bash
sudo bash mooncake-master-92.sh --check
sudo bash mooncake-master-92.sh --execute
sudo bash etcd.sh --check
sudo bash etcd.sh --execute
```

分别在两台启动本机 owners：

```bash
# 92
(set -e; for i in 0 1 2 3 4 5; do sudo bash "store/mooncake-owner-92-$i.sh" --execute; done)
# 93
(set -e; for i in 0 1 2 3 4 5; do sudo bash "store/mooncake-owner-93-$i.sh" --execute; done)
```

在 92 执行 `python3 -B launch.py verify-store`，预期 12 owners、L2 3936 GiB、L3 49160 GiB。接着在 92/93 各启动一个模型：

```bash
# 92：Prefill
sudo bash prefill-92.sh --check
sudo bash prefill-92.sh --execute
# 等该模型 HTTP health 和 gRPC 就绪后
sudo bash sidecar-prefill-92.sh --execute

# 93：Decode
sudo bash decode-93.sh --check
sudo bash decode-93.sh --execute
# 等该模型 HTTP health 和 gRPC 就绪后
sudo bash sidecar-decode-93.sh --execute
```

两个 sidecar 注册后，在 92 执行：

```bash
python3 -B launch.py verify-workers
python3 -B launch.py verify-discovery
sudo bash router.sh --check
sudo bash router.sh --execute
python3 -B check.py
```

`check.py` 检查健康、模型注册、1P+1D discovery、P bootstrap 的 DP1/TP8/PP1 注册和 Store 配额，不发送推理，也不替代逐 GPU 或性能验收。

## 功能与性能验收

首次请求示例（仅在部署完成后执行）：

```bash
curl --noproxy '*' -fsS http://192.168.17.92:39620/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Dynamo-Session-ID: k31-dyn-smoke-001' \
  -d '{"model":"kimi-k3.1-pro","messages":[{"role":"user","content":"请用一句话介绍你自己。"}],"max_tokens":128,"stream":false}'
```

`X-Dynamo-Session-ID` 可用于 Dynamo 路由亲和；默认 KV offload 不依赖此头或 session_latest journal。

进一步验证长请求、KDA/draft KV、冷/热/换盐、L2/L3 restore、流式和工具；视频不测。确认吞吐与 cached-token 指标的实际含义，性能分母使用 **16 GPU**，记录数据集、并发和会话数。本目录没有继承生产或 DS 历史性能结论。
