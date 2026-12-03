# Kimi K3.1 Pro · B300 1P1D Dynamo + vLLM 实验

配置基于 `../production-b300-2p2d-20261120` R9.1，Dynamo 参考 DS 的 2026-12-02 实验。**本目录部署 P92 + D93，共 16 张 B300；已替换原 DS 实验并通过普通/流式/工具调用及 Mooncake Store 回载验收。C160/A240 SWE768 于 2026-12-03 17:42:11 按用户要求停止，模型与本轮配套组件随后全部停止。**

[同负载对比](validation/performance-comparison-20261203/performance.md)：对齐旧 1P1D 达到 C160 后第 21–31 分钟，平均 TTFT 降低 41.22%，P99 降低 62.00%；输出 TPM 下降 2.63%，平均 TPOT 增加 5.74%。本轮尚未达到 40% 正式统计起点，属于临时抽样，不能据此认定整体吞吐提升。

链路：客户端 → Dynamo frontend → Dynamo native sidecar → vllm-rs gRPC → vLLM engine。P→D 用 MooncakeConnector RDMA，P 的外部 KV offload 继续用 MooncakeStore。视频暂不实现。

[改动对比](CHANGES.md) · [启动命令](COMMANDS.md) · [镜像与归档](IMAGES.md) · [关键配置检查](CONFIG_AUDIT.md) · [静态检查回执](validation/static.json)

## 本轮拓扑

| 节点 | 角色 | 并行度 | GPU | HTTP / gRPC | sidecar system |
| --- | --- | --- | --- | --- | --- |
| 92 | Prefill | TP8 / DCP8 / DP1 / PP1 / EP | 0–7 | 39580 / 40580 | 29580 |
| 93 | Decode | TP8 / DCP8 / DP1 / PP1 / EP | 0–7 | 39581 / 40581 | 29581 |

入口为 `http://192.168.17.92:39620/v1`，业务网为 `http://11.11.0.92:39620/v1`，模型名 `kimi-k3.1-pro`。frontend、etcd 和 Mooncake Master 在 92。etcd 端口 53379/53380，Master RPC `11.5.0.92:52561`。

2 个 engine + 2 个 sidecar + frontend + etcd + Master + 12 个 owner，共 19 个容器。Store 沿用 92/93 当前 DS 的各 6 个 owner 配额（L2：92 为 800 GiB，93 为 1,792 GiB）：L2 2,592 GiB，L3 49,160 GiB。独立 namespace、cache prefix、runtime 和 SSD 路径；生产目录不变。

## 保持的计算参数

| 参数 | Prefill | Decode |
| --- | --- | --- |
| max-model-len | 1,048,576 | 同 P |
| max-num-seqs / batched-tokens | 512 / 16,384 | 192 / 2,048 |
| gpu-memory-utilization | 0.94 | 0.97 |
| DSpark | 原 draft、4 tokens、probabilistic/block | 同 P |
| KV / indexer | nvfp4_ds_mla / mxfp4 | 同 P |
| SSM | ReplaySSM、float32、DS layout | 同 P |
| Graph | 原 FULL_AND_PIECEWISE 完整列表 | 原 FULL_DECODE_ONLY JSON |
| MoE | deep_gemm_mega_moe / EP | 同 P |
| D 调度 | — | interval 8 / watermark 0.05 |

权重和摘要沿用生产；不引入 DS 的 TP1/DP、5-token DSpark、Engram 或 EPLB 参数。新版删除了 `--mamba-cache-mode`，本实验移除旧 `align` 参数，保留 prefix caching 和 ReplaySSM。

## 默认 MooncakeStore 缓存

以与 DS 一致的官方 cu135 nightly 为基础，只覆盖 Mooncake 传输握手文件，不修改 Store retention。`session_latest`、journal 和会话 TTL 均保持撤销；KDA 与其他 KV 按原生内容哈希及容量淘汰策略管理，不要求只留会话最新矩阵。

P 保留 `lookup_async=true`、`load_async=true`、`lookup_timeout_s=30.0`、selective lease 和 4 GiB requester buffer。lookup 超时走官方镜像默认查询路径，作为 cache miss 处理。该模式无需 typed session ID 才能 offload。

## 分词与运行边界

Dynamo 固定官方 `1.8.0.dev20261202` wheel；fastokens、8,000,000,000-byte tokenizer cache 沿用 DS；路由亲和 TTL 为 14,400 秒。Dynamo 使用 kimi_k3 reasoning/tool parser，vllm-rs parser 为 none。

本地校验包括 19 条命令 dry-run、29 份基线快照、镜像来源摘要、P/D 源码 CLI 解析。无需重编 Rust/CUDA 或构建新镜像；engine-entrypoint 会先校验并安装 Python 覆盖文件。两台容器 CLI 与 TP8/DCP8 初始化通过，部署期间 16 张 GPU 完成真实 Mooncake P→D 请求。清空 GPU 缓存后，28,771-token 请求从 Store 复用 28,672 token，客户端 cached_tokens 与 P 侧外部计数一致。旧生产三协议、图片、usage 等结果不能直接沿用；视频不在本轮范围。

`topology.json` 和 `launch-templates.json` 生成启动脚本，默认 dry-run。后续部署步骤见 COMMANDS；不会自动停生产服务。包内 wheels 为本轮固定版本，bin 为 DS 的 etcd 固定资产副本，reference 为历史证据，SHA256SUMS 为本次文件摘要。

## Mooncake 与 native sidecar 交接

P 的 `request_handoff_bootstrap_address=11.5.0.92:49600` 开启握手适配：P 为缺失 ID 的请求创建唯一 transfer ID，正常完成时返回 `do_remote_prefill`、transfer ID、实际 connector engine ID 和可达 bootstrap 地址。Dynamo native sidecar 将该 JSON 透传给 D。已有 ID 保留，取消请求不返回有效交接；KDA 的 N−1 截断和原有 block/lease 生命周期不变。

D 通过 bootstrap 查询 P 的 8 个 TP worker；实际 KV 由 P 通过 Mooncake TransferEngine 写入 D，不经过 Store Master 或 SSD。`VLLM_MOONCAKE_CONNECTOR_TIMEOUT=30`、abort timeout 600 秒与 Store lookup 30 秒是不同的超时。bootstrap 端口固定为 49600，TE/ZMQ worker 端口动态分配，节点间需互通。

此前 NIXL push 配置与 DCP8 不兼容：固定源码在 connector 构造时拒绝 DCP > 1，旧参数解析检查遗漏了这一层。本轮 CPU 预检新增实际 Mooncake scheduler 构造；GPU 数据面与工具/SSE 请求已通过实测。覆盖文件和安装器在 `patches/mooncake-handoff/`，默认在引擎容器可写层应用，重复启动校验后复用；基础镜像和主机源码不被修改。

## 实机修正与压测

- DP1 的同机 Rust/Python 握手地址固定 `127.0.0.1`；gRPC、bootstrap、RDMA 仍用原业务地址。
- 仅在 Dynamo 控制容器内将模型元数据的 `model_type` 从 `kimi_k31` 映射为同一 Kimi tokenizer 模式的 `kimi_k3`；引擎读取原模型配置。
- DS 的 10 月 10 日 Dynamo wheel 拒绝 Kimi 工具使用的 visible stop token IDs。12 月 2 日官方 wheel 已通过真实工具调用；前端监控在 `39620/metrics`，Store 监控仍限定 92 的 `127.0.0.1:21503`。
- 首轮 `run-f45047a724bf` 因压测入口遗留的 session_latest 请求字段失败：0 成功、768 个 HTTP 400，无有效性能窗口。已移除这些字段，保留 Dynamo 会话路由头，三个真实 SWE 请求通过后冷重置并启动第 2 轮。
- 语料固定前 768 个会话、67,716 轮；C160/A240 为一组负载，正式统计从 40% 且并发达标后开始。性能报告按 `notes/vllm-pd/PERFORMANCE_OUTPUT.md` 的两表口径。
- 第 2 轮 `run-fc6fd4e021a7` 按用户要求停止：成功 12,016、HTTP 400 失败 1、取消 240。错误请求已定位，根因尚未确认；未在停止后重启或重放。停止时所有 19 个本轮服务容器均退出，16 张 GPU 释放，其他保留服务未动，SSD 文件未删除。

证据：[功能验收](validation/service-acceptance.json)、[真实语料请求验收](validation/corpus-requests.json)、[冷重置](validation/cold-reset-run002.json)、[压测停止](validation/benchmark-stopped-run002.json)、[92 停服](validation/service-stopped-92.json)、[93 停服](validation/service-stopped-93.json)。运行数据在 `performance/c160-a240-swe768-20261203/result/`，不提交原始语料或大体积结果。
