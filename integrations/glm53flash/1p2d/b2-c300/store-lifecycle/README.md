# 满盘回读与主机内存生命周期

[2026-12-24：wide1224 角色与包校验、CUDA 构建和验证](wide1224/README.md)

[2026-12-22：长对话 TTFT、分词缓存、DFlash 与可选 SM120 Decode 配置](GLM53-TTFT-DECODE.md)


本目录基于非 Dynamo B2 C300 余量回填与 Store 失败重算版本（d0a62c19）。P、D 共用一个 vLLM 制品；部署角色选取原有覆盖文件。Router、权重、Graph、并行策略以及每步 token 预算均不在此次修改范围内。

- **淘汰期间的读锁**：目录扫描仍然存在，但不持有读请求依赖的元数据写锁。物理磁盘用量有独立的锁，发布与失效遵守同一锁顺序。不能为缩短扫描而绕过物理容量限制。
- **主机内存与释放**：已取消但尚未出 executor 队列的预取仍占用名额；排队中的 demand 查询取消后可丢弃 hash 列表；空闲 worker 不保留上一笔请求或整组 ZMQ frames。关闭时先停接收，再等待在途线程/原生操作退休，最后释放注册内存。已领取的源页不能仅凭超时释放。此处讨论的是 CPU RAM，不是显存容量。
- **读取错误**：按 key 对照返回的实际字节数与预期 scatter 大小，不能将零字节或短读标为成功。保留得到证明的本地前缀；损坏、缺失或无法确认的外部部分回退重算。不能为了重算而复用尚可能被设备写入的页。无旧 L3 格式迁移步骤，本交付不删除现有数据。
- **已留存的证据与边界**：83 上满缓存的受控读/淘汰测试，各轮均 96 次写入、69 次淘汰、零错误。原路径两轮回读 P99 为 17.04、18.78 ms；锁拆分两轮为 0.0447、0.0442 ms。这是该建模场景的回读耗时，不是线上 TTFT。82/83 的四组真实 REP→Store RPC 合计 72,000 次、36,160 次排队预取取消；同 PID 首轮排空到冷却的匿名 PSS 增量为 40–132 KiB，线程数和 FD 平稳。没有观察到该路径持续线性泄漏，不代表排除所有 OOM。未以新版本重跑 C300 或推理性能 ABBA。

## D 端已选择直传时不再等待 Store

- 仅限内置 MooncakeConnector → MooncakeStoreConnector 且两者都是 kv_consumer、未启用 Decode 保存或查询预取。远端身份完整且第一路返回正数异步拉取时，第二路不会拿到加载配额，跳过其匹配查询。两路仍都收到分配与结束通知。直传未命中时仍按原顺序查 Store；此处不改变已发起传输的失败处理。
- P/D 共用的查询修复：REQ_CORRELATE 丢弃上一笔迟到回复时，POLLIN 后的非阻塞接收可能返回 Again。继续在**原截止时间**内等当前回复，不重新发送、不扩大超时。仅处理接收阶段，不重试发送。
- 在新旧 D 镜像中用标准输入运行本目录的 probe_lookup_stall.py。旧版加 --legacy，验证直传会跟着无关查询等待；新版验证直传立即准入，并让旧回复在下一笔发出后才到达。采用真实调度方法与 ZMQ IPC、受控 REP 回复，检查回退加载计划而非 GPU 数据搬运。
- 87/88 各版本冷 8 条、热 8 条实测：D 查询由 16 降至 0，重复请求均命中 16,896/16,930 token，P 仍有实际 Store 读回。仅用于功能验收，不据此推算公网 TTFT。

## 从固定制品制备

以仓库根目录为工作目录。Worker 侧提供与本目录 native-lock.json 逐项一致的三个 ELF 文件。Master/owner 使用单独的源码基线和锁，不能用服务端的 CPython 扩展替换 vLLM 的 ABI3 扩展。

    p=integrations/glm53flash/1p2d/b2-c300
    python3.14 -B "$p/image-source/prepare.py" "$NEW_CONTEXT" --lifecycle-native "$VERIFIED_WORKER_ELFS"
    python3.14 -B "$p/store-lifecycle/native-source/prepare-store.py" "$SERVER_DEPLOY" "$VERIFIED_DEPS" "$NEW_STORE_CONTEXT"

部署时核对两节点精确镜像 ID 和原有启动参数；不带旧源码 bind。只在主动验收时对全安装树做 SHA 校验，每个请求不执行该校验。使用独立的新 L3 目录验收，不挂载或清空旧盘。仅重启 vLLM 的复用验收需证明同一 key 的唯一副本位于 LOCAL_DISK、新 vLLM 实际读回完整字节、Store/Master 未重启；只看请求成功或总命中率不够。

## 部署边界

- Git 中的 artifact-lock.json 固定基础镜像、同一 P/D 产物及配套 Master/owner 镜像；原 Router 不变。private ELF 仅在 Store 镜像使用。若模板显式设置 LD_LIBRARY_PATH，须前置 /opt/glm53-store-lib 后保留原 CUDA/驱动路径，不能覆盖掉它们。
- 使用新 L3 时，Master 启用 enable_fenced_offload_mailbox，独立 bucket owner 启用 MC_STORE_OFFLOAD_PAYLOAD_V1=1，classic RDMA worker 使用 MC_STORE_CLASSIC_RDMA_DRAIN=1（非 TENT、非 memcpy）。每个 Master 至多保留 64 条领取/隔离记录；offload_claim_segment_budget_gib 按实际挂载段配置。三段合计 2324 GiB，允许三者同时领取；这是对既有段的保留上限，不是额外分配 1300 GiB 主存。不要按 key 大小估算该限额。
- 如领取方失联，超时只撤销发布资格，不证明 RDMA 退休。未证明安全的映射保持隔离，有可能暂时不能新挂载；不阻塞已经挂载的无关 L2 GET。替换/重启 Master 前必须排空领取或先停旧 worker 并确认映射不再可读；不把隔离状态宣称为跨 Master 崩溃持久化。单独重启 vLLM 与重启 Master 是不同操作。本路径不适用于 HA、快照、CXL 或旧 worker 混部。
- CUDA 读完 staging 后按设备/批确认，不逐分片等待，也不做 cudaDeviceSynchronize；若运行时无法证明已有设备写入结束，不会把页交回。普通 miss、坏 KV 与设备不可恢复错误不是同一类故障。

配套制品在 83 的原生回归中，一批读取两个不同的 4,194,317 字节磁盘对象和一个不存在的 key，结果为 [4194317, -704, 4194317]；两个命中的主机目标缓冲按字节相符，miss 缓冲未改写。这验证批量协议与返回值，不替代真实 GPU vLLM 重启复用。

**82 真服务重启验收（e48439e3382f）**：冻结 GLM DEP4 P 真实请求写入专属新 L3；确认原 key 唯一可用副本为 LOCAL_DISK，仅重启 P，Master/owner 的 PID 和 start ticks 保持不变。原请求与重放均为 787 个输入 token，重放命中 768 token；GET 返回 50,462,720 字节，等于该原始对象的完整大小，答案一致。结果文件 SHA256 为 49088c5175a4f63a543a0a4b2570ac8a2a66b999e9919d0615fd2eccff095d14。首轮验证未获稳定磁盘快照并回滚，未算通过。本验收不涉及旧 L3 数据，不表示重启 Master 后仍可复用其未退休租约。

## 三节点部署参数

Master 与 Router 放在 P 主机，三台机器各运行一个 owner，L2 分别 1024、650、650 GiB；L3 各 2560 GiB，逻辑和物理上限一致。注册前检查内存、同盘余量与 RDMA 拓扑。

- Master：显式设置 `--eviction_high_watermark_ratio=0.95 --eviction_ratio=0.10 --enable_offload=true --offload_on_evict=false --enable_fenced_offload_mailbox=true --offload_claim_segment_budget_gib=2324`。L2 按对象目标比例淘汰，不是精确释放 10% 的总字节。
- owner：`MC_STORE_OFFLOAD_PAYLOAD_V1=1`，`MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY=lru`，`MOONCAKE_OFFLOAD_ENABLE_DISK_WATERMARK_EVICTION=true`，`MOONCAKE_OFFLOAD_DISK_EVICTION_HIGH_WATERMARK_RATIO=0.95`，`MOONCAKE_OFFLOAD_DISK_EVICTION_LOW_WATERMARK_RATIO=0.85`。L3 按各 owner 的配额触发，整桶回收。
- V2 按实际段大小核算并发保护预算；去掉 2048 GiB 固定上限，仅接受非零且转换成字节不溢出 uint64 的数值。此处 2324 GiB 支持三个 owner 各领一笔，不是给 Master 进程分配等量内存。停读确认、超时隔离与释放顺序不变。
- 切换 Master 要新建独立池并排空旧请求，不把旧桶目录重新挂到新池。镜像锁指向新 Master 镜像；单独部署的存储 owner 可沿用已验证的同 SHA 客户端和依赖。
