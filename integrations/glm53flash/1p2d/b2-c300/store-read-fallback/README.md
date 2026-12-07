# Mooncake Store 读失败降级 · 2026-12-07

基于 C300 的 `legacybf1205a` 移植 12 月 6 日 Kimi 共享 KV 读失败补丁（源补丁 SHA-256 `69c8977032b222429f4d7c945da870c0e485dd33985e5982ea4ce2b6a5f6611d`）。GLM 旧版已有失败后按请求旁路 Store 读的机制；本次只把实际发起、尚未完成的异步 Store 读归为 Store 故障，降级后同时跳过预取和需求查找。允许失败与全 rank 完成分开上报；仍由原引擎负责完成、释放和按配置重算或终止。不改 P→D 直连、传输 timeout、Router 或 Store 镜像；不覆盖原生读取始终不返回的情况。

- 原镜像内 scheduler SHA-256：`317325d5cab05e30123aa9e586410008ee6d476a770d94110d5d689468d530af`。
- 衍生镜像内 scheduler SHA-256：`4a407b19617339ba321f547166e579daa5ba5db239fcd706545ef225d607af49`。
- 82 上核验的镜像：`local/glm53flash-k5:c300-legacybf1205a-store-fallback-20261207`（`sha256:e3ed1744798219c708f87526ec73f8eb66d1a4896df726e96fdb3f3c71c541d3`）。

在已有锁定基础镜像的节点以有 Docker 权限的账号运行 `bash build.sh [基础镜像本地标签]`。只加入一个 Python 文件，不拉取镜像、不启动模型；从停止状态的验收容器核对文件 SHA 和继承配置。本地重构建的镜像 ID 可能不同；正式 P/D 应使用同一个验收后的产物，保留原 P/D overlays，不得以 bind 覆盖这个 Store scheduler。历史 C300 数据仍对应原镜像。

CPU 回放：`python3 -B test_store_read_fallback.py`。覆盖同批或分开上报失败与完成、按请求跳过查找和预取、正常同前缀命中、P→D 失败不误判、取消后迟到回报。未做 GLM 真实 RDMA 故障注入或新压测。
