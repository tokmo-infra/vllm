# 82/87/88 · B2 余量回填（不接入 Dynamo）

发布依据：2026-12-05，SWE C300/U450，`legacybf1205a` / `run-358558b586d5`。27,898 轮成功、0 失败，289 轮因不足以继续维持并发而收尾取消。14–15 万输入段平均 9,433.51 万 TPM，输出 10,273 tok/s，TTFT P50/P90/P99 为 4.56/9.19/17.49 秒；正式计分全窗 TTFT P50/P99 为 4.93/20.45 秒。原空流请求和已知工具文本 NUL 样本本轮通过；数据集仍用原 `open-swe-traces`，不将结果归因于清洗插件，也不视作所有传输超时已修复。

## 固定运行配置

| 位置 | 配置 |
| --- | --- |
| vLLM · P/D 共用 | `runtime-lock.json` 的 engine_image_id（073b4fbde037…），Python frontend、TP1/EP、主 KV NVFP4、DFlash2 K5。镜像之外还必须挂载各自锁定的源码；不能只部署相同标签或向 11 月引擎直接覆盖这些 Python 文件。 |
| 82 · P0/P1 | 各 DEP4、2 个 API worker、24 seq、1536 总预算、512 基础阈值、自适应和两请求一长一短余量回填、Graph 144、显存比例 0.94。两条长请求均分；短请求未消费的份额让给长请求；三条及以上沿用冻结阈值。 |
| 87/88 · D0 | 各 DEP8、1 个 API worker、32 seq、1024 总预算、FULL_DECODE_ONLY / Graph 192、显存比例 0.95。D 不加载 P scheduler；connector 保留既有描述符前刷新，另用唯一 inproc monitor 名避免 FD 复用冲突。 |
| Router | 旧 b697e5b05494…，P `cache_aware`（绝对/相对失衡阈值 1 / 1.1），D `round_robin`，禁重试。新源码去掉二次媒体处理，须另行构建才能替换历史镜像。 |
| Mooncake | 固定 Store/Master 镜像 5c2b06f3d23f…；RDMA P→D + Store，L2 按 82=600 GiB、87/88 各 1024 GiB，L3 每台独立盘配额 2 TB（2×10¹² B）。保留独立分词、编译和 KV 缓存目录；不要与旧实验共享缓存 namespace。 |

## 历史 C300 配置复现（非当前修复镜像部署方法）

1. 从已验收节点归档或制品仓导入锁定的 engine、Store/Master 和 Router 镜像；用 `docker image inspect --format '{{.Id}}' IMAGE` 核对完整 ID。不要用旧 MTP 版的 `launch.sh` 启动这个配置。此目录不分发基础镜像、模型、生产密钥或私有启动模板。
2. 使用同集群的 B2 启动模板（保留原 GPU/NUMA、RDMA NIC、模型目录、端口及 tokenizer cache），从受控环境注入密钥。保持 MultiConnector 的直接交接加 Store 两层配置；按锁文件核对各角色参数。先启 Master/Store，再启 P/D 和 Router。
3. 用下列命令校验文件，并输出需插在各自 `docker create` 镜像参数**之前**的只读 bind flags。替换同目标的旧挂载，不要重复追加。无启动模板的环境先补齐本地拓扑、RDMA、存储和模型参数，不要仅用这些 flags 直接启动。

~~~bash
python3 -B integrations/glm53flash/1p2d/b2-c300/check.py
python3 -B integrations/glm53flash/1p2d/b2-c300/check.py --mounts p
python3 -B integrations/glm53flash/1p2d/b2-c300/check.py --mounts d
~~~

1. 检查 8P/16D 就绪、P/D 同一镜像 ID、容器内 overlay SHA、三协议 streaming/usage/终态、Router 低并发分布和长前缀复用。正式复测使用独立冷缓存，C300/U450，55% 后开始计分，不能维持并发时停止；289 条为该轮终止口径，不能计入失败率。

`p.patch` 和 `d.patch` 是相对各自现场前置 overlay 的最小增量；锁定后的完整文件在 `overlays/`。两份补丁均已反向再重应用并逐字节比较；CPU 调度 12 例及真实 libzmq 旧地址碰撞、128 次新 monitor 和异常清理通过。历史 C300 的 D overlay 为 41dc0000；后续连接恢复版本见下。不能把历史吞吐记在新修复名下。

## 后续部署

当前修复叠加在上述基线上。按[生命周期修复说明](store-lifecycle/README.md)制备服务端与 vLLM 制品；下列 fallback 是历史发布，不应将其标识误当最终有效身份。

- 共享 KV 失败降级使用 [补丁镜像](store-read-fallback/README.md)。保持原 P/D overlays 和 Router / Store 镜像不变；该镜像未参与上面的历史 C300。
- 新建 P/D vLLM 时加入 `--override-generation-config '{"temperature":0.1}'`。已有 override JSON 则合并该键，保留其他配置。请求不传温度时使用 0.1；显式传值（包括 0）优先。历史 C300 模板和现有容器不改。

## D 端 KV 交接：发送前恢复

- 同一 engine、TP、PP、地址下的闲置 DEALER 和布局 ACK 绑定到一代连接。失效时只清理对应代，不关闭别的请求借用中的连接。迟到的响应不更新新代。
- 只在描述符尚未发送或单帧非阻塞 send 返回 Again（明确未入队）时允许换一次新连接。即使地址没变也不用旧连接，换连接时携带完整布局。健康连接不增加目录查询；即使是新连接，发送成功后也不能因断连或接收超时重放请求。既有显式 LAYOUT_MISS 协商、KV 就绪与释放协议不变。
- 复验：在本目录运行 `python -B test_peer_recovery.py` 和 `python -B check.py`。故障测试不等同公网性能验收。
- 部署需另外核对物理链路。将 TCP 控制口与大块 KV 注册分离时，需同时检查 P/D 的直传和 Store 设备列表、owner 的 device_names 及真实注册；不要按网卡编号跨机照抄。核对各口 DSCP、PFC、实际优先级计数和 TCP 重传。若驱动没有全局流量类别接口，按交换机策略在应用设置对应类别。不能把控制面超时当成 Store miss 或 GPU 过热。
