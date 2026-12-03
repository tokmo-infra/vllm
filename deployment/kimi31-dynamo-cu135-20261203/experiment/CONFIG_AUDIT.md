# 关键配置复核

## lookup 超时

P 的 MultiConnector 内部 MooncakeStoreConnector 已显式配置 `lookup_timeout_s=30.0`，lookup_async/load_async 均开启。该值控制 Store 查询的排队和 RPC 等待，超时按 cache miss 处理；独立于 Dynamo TCP timeout 60 秒、active request expiry 3600 秒及 sidecar 启动 deadline 9000 秒。

## 镜像兼容

选定与 DS 一致的官方 cu135 nightly 1b7ddf0，固定 image ID/digest。KDA retention 补丁保持撤销，使用镜像原生 MooncakeStore 策略。仅 Mooncake 传输 scheduler 使用本分支握手覆盖文件，启动前核对基础文件和覆盖文件 SHA256。源码解析 P/D 引擎参数通过，两台实际容器检查与 16 GPU 启动已通过。GPU 启动前先设置 CUDA compat 库路径，ptxas 使用镜像中的 Blackwell 版本。

删除新版不接受的 `--mamba-cache-mode`，不再传旧的 video 和 skip_kimi_decode_vision 定制参数；删除当前源码不用的旧环境开关。DSpark 显式固定非 adaptive verification。新的 D 视觉加载和内存池容量需要实测。

## 默认缓存策略

本轮不启用 session_latest，也不配置 journal、会话 TTL 或跨 P 协调。KDA 和其他 KV 由官方原生策略保留与淘汰；无需 typed session ID 才能 offload。保留生产的 selective lease、新 cache prefix 和 Store 容量隔离。

## 事件、传输与配置遗漏

- P ZMQ publisher/replay 改为 `tcp://*:41580` / `tcp://*:42580`，匹配固定源码的 bind 判断；不能将普通节点 IP 误用为 connect 模式。sidecar 的可达端点和实际事件订阅需联调。
- P→D 切换 Mooncake RDMA，P/D 使用同一 120 秒 lease、GID 3 和对应 NIC。P 发布 `11.5.0.92:49600` 作为请求交接 bootstrap；没有配置会关闭内置 bootstrap 的 `bootstrap_server_address`。P/D hash 均为 sha256，真实冷请求、流式、工具和 GPU-reset Store 回载已通过。
- Dynamo fastokens、8,000,000,000-byte tokenizer cache、etcd binary 摘要与 DS 相同；Dynamo wheel 更新到 1.8.0.dev20261202 以支持 Kimi 工具可见停止符。
- 活跃节点、发现卡数量、启动脚本、Store 汇总都已统一为 P92 + D93；Docker --name/--platform 参数顺序已修正。
- 生产计算参数保持；旧 Python API middleware/renderer worker 不进入 native serving 链路，生产协议验收不自动继承。视频不在本轮范围。

本地证据：static.json、source-engine-cli.json、config-audit.json。它们不代表已完成镜像、GPU 或性能验收。

来源复核：27 份原文件仍与快照相同；DS 的 P/D 脚本在快照后新增了 reliable-push overlay。本实验已经切换为 Mooncake，不使用该 NIXL reliable-push overlay。原始快照和当前摘要差异记录在 config-audit.json。

## Mooncake 切换复核

固定源码的 NIXL push 明确拒绝 DCP > 1；此前 CLI 解析不能证明 connector 能初始化。现已替换该路径，补充 TP8/DCP8 scheduler 构造与 P 返回交接参数的 CPU 检查。Dynamo sidecar/前端采用官方 12 月 2 日 wheel，P 的 MultiConnector 仍保留默认 Store。

本地回归覆盖 ID 自动生成/保留/唯一性、重复 admission、N−1 截断、正常完成、取消和 D 消费交接参数。相关 HMA/hybrid CPU suite 为 241 passed，含本机 mock worker teardown 告警，详见 validation/mooncake-handoff.json；不视为 GPU 验收。

- 实机 DP1 启动修正：native `--data-parallel-address=127.0.0.1`，匹配 Python `ParallelConfig` 在 DP1 下的默认 `VLLM_DP_MASTER_IP`。仅用于同机 Rust/Python 握手；gRPC、bootstrap 和 RDMA 仍走业务/RoCE IP。

- 控制面 tokenizer 元数据仅映射顶层 model_type=kimi_k3，原始 config SHA256 与唯一字段差异由启动检查核验。引擎模型文件不变。
- 真实语料请求经过原生客户端 builder 验证；请求体不含 session_id/session_params。X-Dynamo-Session-ID 只做路由亲和，不开启 session_latest。
- Store L2 92/93=800/1792 GiB，L3=24312/24848 GiB；L3 未缩容。
