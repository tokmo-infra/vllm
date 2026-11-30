# GLM-5.3-Flash NVFP4 · 85/86 现役部署（2026-11-30）

85 运行两组 TP1/DEP4 Prefill 和 Router，86 运行一组 TP1/DEP8 Decode 和 Mooncake Master，两台各一个 Store。三个引擎均为 Python 前端，每实例 3 个 API worker。DFlash2 固定 K5，主 KV 为 NVFP4、草稿 KV 为 FP8；P 使用默认包，D 使用 /opt/glm-r6/d。引擎镜像 a6673f40e7a3 的标签含历史名称 rust；完整固定版本见 [镜像清单](release/deployed-images.tsv)。

| 节点 / GPU | HTTP / bootstrap / DP RPC | seq / batch tokens / Graph 上限 |
| --- | --- | --- |
| 85 P0 / 0–3 | 28483 / 29083 / 29550 | 24 / 2048 / 144 |
| 85 P1 / 4–7 | 28493 / 29093 / 29650 | 24 / 2048 / 144 |
| 86 D0 / 0–7 | 28483 / 29083 / 29550 | 32 / 1024 / 192 |

Router 的 P 策略为 cache_aware，D 为 round_robin，禁用请求重试。运行实例已核对以下四项：每 2 秒检查，单次超时 1 秒，连续失败 2 次摘除，连续成功 5 次恢复。

~~~bash
--health-check-interval-secs 2 --health-check-timeout-secs 1 --health-failure-threshold 2 --health-success-threshold 5
~~~

## 空机恢复

以下从源码树 integrations/glm53flash/1p1d 执行。完整源码 ZIP 解压后在 vllm/ 下。两台的 Linux amd64、RTX 6000D ×8、驱动、Docker classic overlay2、NVIDIA Container Toolkit、RDMA、接口、GID 与端口均须匹配 [现场参数](live/infra/deploy.env)。/data 为独立挂载，L2 在 85/86 为 650/750 GiB，L3 每台 2 TB，冷部署另需预留 200 GiB。准备 tokmo-bench 组和系统工具。

1. 在两台按 [镜像恢复说明](release/README.md) 导入引擎及其基底；85 还需 Router、Mooncake，86 还需 Mooncake。源码 ZIP 不含镜像层，交付时同时复制 release-artifacts/、infra-images/ 及相邻的公共基底目录。
2. 准备现场版本的主模型和草稿模型。由管理员在两台安全安装相同的 64 位十六进制引擎密钥（路径见 live/infra/deploy.env 的 INTERNAL_API_KEY_FILE，root:root，0600）。权重与密钥独立交付。
3. 在空闲主机以 root 执行如下步骤。init-host 安装 NUMA 包装、tokenizer epoch、编译缓存目录以及原版引擎启动包；validate 从当前镜像生成新的 GPU 和 PD 配置回执。不应拷贝历史回执。

~~~bash
# 两台分别设置：85 用 p，86 用 d1
export NODE_ROLE=p
p=$PWD
(cd /data/models/GLM-5.3-Flash-NVFP4 && sha256sum --strict -c "$p/live/weights/model.sha256")
(cd /data/models/GLM-5.3-Flash-DFlash2 && sha256sum --strict -c "$p/live/weights/draft.sha256")
bash launch.sh dry-run
bash launch.sh init-host
bash launch.sh validate
~~~

两侧验证通过后按顺序启动：

~~~bash
# 86
NODE_ROLE=d1 bash launch.sh master
# Master 就绪后，两台各启动 Store，再启动引擎
bash launch.sh store
bash launch.sh models
# 两个 Store 及三个引擎均已就绪，在 85 执行
NODE_ROLE=p bash launch.sh router
~~~

## 验收与客户端

入口 http://11.1.0.85:28300/v1，模型名 glm-5.3-flash。工作站可使用 SSH 本地转发到 127.0.0.1:28300；dsh 的协议为 openai-completions，ZCode 为 openai-chat-completions。使用客户端凭据，推理强度选 low。

~~~bash
curl -fsS http://11.1.0.85:28300/readiness
curl -fsSN http://11.1.0.85:28300/v1/chat/completions -H "Authorization: Bearer $CLIENT_API_KEY" -H 'Content-Type: application/json' --data-binary @live/samples/pelican-svg.json
~~~

验证 P/D 均为 8/8，流式请求有内容及 [DONE]。[单并发请求](live/samples/) 中 SVG 和短推理使用 temperature=0、seed=42、reasoning_effort=low，输出上限 1536 / 384。首 token 后的速度按 (completion_tokens−1)/(最后内容事件时间−首个推理或正文事件时间) 计算。历史为 133.0 / 103.8 tok/s，同配置复测为 135.8 / 75.9；这些是观测值，不是验收阈值。新 Router 策略未做故障注入或 C160 压测。
