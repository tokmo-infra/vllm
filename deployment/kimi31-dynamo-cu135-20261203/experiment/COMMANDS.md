# 1P1D 实验检查与启动

以下为部署和检查命令。仅使用 92/93 两台、16 张 GPU；先安排它们的 GPU、RAM 和 SSD 资源，脚本不会自动停止现有服务。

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

92 的 `/data2` 当前约 2701 GiB 可用；保留原 L3 2560 GiB，两台启动检查的磁盘余量均设为 128 GiB；93 的 `/data2` 在语料准备后约 2515 GiB 可用，保留原 L3 2352 GiB。原 DS 的独立服务停机并释放 RAM/GPU 后启动本实验。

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

在 92 执行 `python3 -B launch.py verify-store`，预期 12 owners、L2 2592 GiB、L3 49160 GiB。接着在 92/93 各启动一个模型：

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

## 当前压测操作

本轮 `run-fc6fd4e021a7` 与模型服务已于 2026-12-03 按用户要求停止。下面保留复现命令；停止回执与性能对比见 README。

先完成 `python3 ops/accept_service.py`（92）和容器内 `performance/c160-a240-swe768-20261203/check_corpus_requests.py`（93），再在 92 执行 `python3 ops/clear_benchmark_cache.py --run-number N`。将两份验收及新冷重置回执同步到 93 后，执行 `sudo python3 ops/start_benchmark.py --run-number N`。必须使用新 run number，不覆盖旧轮次；启动器核对语料/客户端/请求 builder 摘要及 10 分钟内的冷重置。

在 93 执行 `python3 ops/report_minute.py --run-number 2 --minutes 10` 生成互不重叠的临时两表报告；正式统计用 `--formal`。第 1 轮失败证据保留，第 2 轮为修正请求字段后的负载。前端 metrics 为 `http://11.5.0.92:39620/metrics`，P/D 与前端由客户端每 5 秒采集；Store Master 只监听 92 loopback，按实机快照核对配额。
