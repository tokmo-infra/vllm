# Kimi K3.1 Pro · B300 R9.1 运维交付

当前配置为完整 **2P2D**：P57/P92、D90/D93，32 张 B300；Router 和 Mooncake Master 在 92。四个角色均沿用生产参数与接口适配，并包含 DCP 本地 logits 显存优化。

业务网 OpenAI base URL：`http://11.11.0.92:19620/v1`。管理网上游：`http://192.168.17.92:19620/v1`。模型别名：`kimi-k3.1-pro`；Router 指标端口：`19621`。

| 节点 | 模型角色 | Store owners |
|---|---|---|
| 57 | Prefill，TP8/DCP8 | 0、1、3、4、5 |
| 92 | Prefill，TP8/DCP8；生产 Router、Master | 0–5 |
| 90 | Decode，TP8/DCP8 | 0–5 |
| 93 | Decode，TP8/DCP8 | 0–5 |

Store 共 **23 个 owner**，L2 **7,936 GiB**，L3 **89,024 GiB（86.94 TiB）**。所有容量、磁盘路径、NUMA 和网卡配置保持原生产设置。恢复前清理迁回节点的旧实验 KV；已有 P57/D90 的缓存与生产 Master 保持服务。

显存优化按每个 DCP rank 实际处理的本地上下文宽度分配 logits 临时缓冲区。DCP8 下宽度从 1,048,576 缩为 131,072，减少重复预留，为 KV 缓存释放空间。全局上下文上限、模型权重、计算精度和既有量化设置不变，P 侧 indexer 沿用生产精度。

Chat Completions 支持内联图片及每次最多一段 MP4；Responses、Messages 支持已验收的文本、图片与相应流式接口。动态工具、工具返回历史、assistant 文本续写、Responses developer、usage 和缓存语义继续保留。单图原始文件上限 4 MiB，单段 MP4 上限 100 MB；视觉 token 与解码内存预算仍适用。

Router 使用 cache_aware Prefill、round_robin Decode；请求超时 3600 秒，worker 启动等待 7200 秒。健康检查每 2 秒一次、1 秒超时，连续失败 2 次隔离，连续成功 5 次恢复。缓存沿用原生容量淘汰，无需 Redis 租约服务；TTL 字段不提供定点失效或两档写入计费承诺。

[部署与运维](COMMANDS.md) · [更新说明](CHANGES.md) · [容量与端口](CAPACITY.md) · [固定镜像](IMAGES.md) · [版本与拓扑](RELEASE.json) · [本轮验收](acceptance/rollout-r9.1.json)
