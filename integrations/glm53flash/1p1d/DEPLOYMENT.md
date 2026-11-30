# GLM-5.3-Flash NVFP4 · 85/86 1P1D

85 运行两套 DEP4 Prefill 和 Router，86 运行一套 DEP8 Decode 和 Mooncake Master；两台各运行一个 Store。82/83 的 MTP3 部署保持原配置。访问入口：`http://11.1.0.85:28300/v1`，模型名 `glm-5.3-flash`。

## 镜像与配置

85/86 当前运行 C160 对照镜像 `local/glm53-r6:kv-rust-1130-anchor2`（`a6673f40e7a3`），仅将前端切换为 Python 三 worker，DFlash2、端口和 Mooncake 配置沿用原值。下方源码发布镜像是独立制品，重建后按新镜像 ID 验收。

P0、P1、D0 共用 `local/glm53-r6:peer-recovery-rust-1130`，ID `sha256:1eeb92c9ef57918180a9eb3d84e77717b80d1527d9f15923cacf7cf9aca1d6f8`。P 使用默认 Python 包，D 使用镜像内 `/opt/glm-r6/d` 角色包。配套 Router 为 `router:glm53flash-api-v7-20261124`（`b697e5b05494`），Mooncake 为 `local/glm53flash-mooncake:source-71973589`（`5c2b06f3d23f`）。[导入与构建](release/README.md)。

| 节点 / 实例 | GPU / DEP | HTTP / KV bootstrap / DP RPC | seq / batch tokens / Graph 上限 |
| --- | --- | --- | --- |
| 85 / P0 | 0–3 / 4 | 28483 / 29083 / 29550 | 24 / 2048 / 144 |
| 85 / P1 | 4–7 / 4 | 28493 / 29093 / 29650 | 24 / 2048 / 144 |
| 86 / D0 | 0–7 / 8 | 28483 / 29083 / 29550 | 32 / 1024 / 192 |

- **Python 前端**：默认每个 vLLM 实例 3 个 API worker，共用一个监听端口。Chat Completions、Responses、Messages 经 Router 访问；Responses 续聊传完整历史。可设 `RUST_FRONTEND=1` 使用 Rust 单 worker。
- **DFlash2**：脚本指定 `method=dflash`、步长 5、草稿 KV FP8；主模型 KV NVFP4。保留 TP1 + EP、V2 runner、异步和 CUDA Graph。P 使用引擎默认图模式，D 使用 `FULL_DECODE_ONLY`；图上限为 seq × (step + 1)。FlashInfer 使用启动自动调优结果。
- **KV**：紧凑草稿 KV、P 侧共享前缀检查点、异步 lookup、有界 GPU 保存（默认 96 块）、失效检查点清理由脚本启用。P→D 使用 Mooncake RDMA，Router 的 P 策略是缓存亲和，D 策略是 DP 轮询。Mooncake 对端恢复在描述符发送前有界等待，发送后沿用原失败路径，不重放。
- **业务缓存**：每台分词共享池 16 GiB，每 API 进程 L1 128 MiB。Mooncake L2：85 为 650 GiB、86 为 750 GiB；高水位 95%。两台 L3 各 2 TB，LRU，路径 `/data/l3/<SERVICE_PREFIX>`。
- **编译缓存**：`/var/cache/glm53-c32-1126/peerfix-r6/compile/{p0,p1,d0}` 挂到 `/root/.cache`，各自的 `tilelang` 子目录另挂 `/root/.tilelang`。首次成功启动后保留，后续同配置复用；组间只清理业务缓存。

## 启动顺序

两台导入同一引擎镜像，并各自导入所需配套镜像。把 `launch.sh`、`deploy.env`、`numa_wrapper.sh` 放在同一目录；用 `deploy.env` 覆盖地址、端口、镜像。两台准备内容相同的 `engine.key`（root:root，0600）；此 key 仅供 Router 访问引擎。检查 `/data` 独立挂载、L3 空间、GPU、网卡和端口。默认网卡 `ens86np0`、GID 3，P0 为 `mlx5_2,mlx5_3`，P1 为 `mlx5_4,mlx5_5`，D 使用四张 HCA。

```bash
# 86：Master（RPC 61741，metadata 61742，metrics 61743）
NODE_ROLE=d1 bash launch.sh master
# 85 / 86：启动引擎，可并行
NODE_ROLE=p  bash launch.sh models    # 85
NODE_ROLE=d1 bash launch.sh models    # 86
NODE_ROLE=p  bash launch.sh wait      # 85，等待三个引擎
# 引擎就绪后挂载 Store（RPC 61744，health 61745）
NODE_ROLE=p  bash launch.sh store     # 85
NODE_ROLE=d1 bash launch.sh store     # 86
NODE_ROLE=p  bash launch.sh router    # 85，API 28300，metrics 28301
```

`NODE_ROLE=p bash launch.sh dry-run` 或 `NODE_ROLE=d1 bash launch.sh dry-run` 可查看展开命令。客户端示例不带引擎 key：

```bash
curl -fsS http://11.1.0.85:28300/readiness
curl -fsS http://11.1.0.85:28300/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"用一句话解释月食。"}],"max_tokens":128}'
```

换 P/D 容器后核对业务 IP、端口和镜像 ID；若引擎 UUID 变更，排空后刷新 Router 注册，再验证真实 P→D。Store/Master 恢复后核对两侧注册、容量和前缀读写。压测前按环境流程排空并清理本任务 GPU/L2/L3 业务缓存，保留编译缓存。C160 为 240 用户、240 样本、思考 max、输出上限 4096，统计 55% 后至自然欠载的完整分钟。
