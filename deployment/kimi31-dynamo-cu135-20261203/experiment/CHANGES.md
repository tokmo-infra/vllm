# K3.1 生产 → 1P1D Dynamo 实验对比

| 项目 | K3.1 生产 R9.1 | 本实验 |
| --- | --- | --- |
| 拓扑 | P57/P92 + D90/D93，32 GPU | **P92 + D93，16 GPU**；每角色 TP8/DCP8/DP1/PP1/EP |
| 模型镜像 | 生产定制镜像，源码 062c9fa9c | 官方 cu135 nightly 1b7ddf0，固定 image ID / digest，加 SHA256 校验的 Mooncake 握手覆盖文件 |
| 源码归档 | deploy/b300-kimi31-production | tokmo 独立分支 experiment/b300-kimi31-dynamo-cu135-20261203 |
| Router / worker 前端 | vllm-router + Python HTTP | Dynamo frontend + 2 个 native sidecar + vllm-rs gRPC |
| 服务入口 | 19620 | 独立 39620；etcd 53379/53380 |
| P→D | MooncakeConnector RDMA | Mooncake RDMA；适配 native sidecar 请求交接；P/D lease 120 秒 |
| P 外部 KV cache | MooncakeStore L2/L3 | 保留；P MultiConnector = Mooncake producer + Store，D 仅 Mooncake consumer |
| Store lookup | 未显式设置 | **lookup_timeout_s=30.0**，包含异步查找排队/RPC；不是 HTTP 请求超时 |
| KDA retention | all | 使用官方默认内容哈希/容量淘汰策略；已撤销 session_latest 补丁及相关配置 |
| 其余 KV | 原生容量与淘汰策略 | Attention/indexer/draft 保留；隔离新 cache prefix |
| Store owners | 4 节点 23 个；L2 7936 / L3 89024 GiB | 92/93 的 12 个；L2 2592 / L3 49160 GiB；配额取当前 DS：92 L2 800、93 L2 1792 GiB；L3、NUMA、磁盘不改 |
| 分词缓存 | 生产 Python 定制 | 与 DS 一致：fastokens + 8,000,000,000 bytes；固定 Dynamo 1.8.0.dev20261202 wheel |
| 权重 / draft / DSpark | K3.1 Pro、原 draft、4 tokens | 保留；显式 adaptive verification=false |
| 调度 / 量化 / Graph | P 512/16384/0.94；D 192/2048/0.97；原 Graph JSON | 保留 TP/DCP、量化、SSM、MoE 与调度参数 |
| Mamba CLI | --mamba-cache-mode align | 新版已移除该 CLI；移除旧参数，保持 prefix caching / ReplaySSM |
| D 视觉定制 | skip_kimi_decode_vision | 选定官方源码不包含该定制；移除，D 实际 KV 容量待测 |
| 视频 | 生产视频扩展 | 暂不移植，移除旧 video 参数；不宣称视频支持 |
| CUDA / Triton | 原镜像运行环境 | 启用 CUDA compatibility；先加载 compat 库，再定位并校验 Blackwell ptxas |
| KV 事件 | 未接入 Dynamo 路由链路 | P 的 ZMQ 41580 / replay 42580 使用 tcp://* 绑定监听 |
| 路由亲和 | 生产 cache_aware / round_robin | Dynamo KV + 14400 秒 affinity；不依赖会话 ID 开启 offload |
| 运行状态 | 生产历史验收 | 92/93 已部署并验收；C160/A240 第 2 轮与模型服务已按用户要求停止，同负载抽样对比已归档 |

命令差异见 [production-to-experiment.patch](reference/production-to-experiment.patch)，保留参数的自动核对见 [static.json](validation/static.json)。
