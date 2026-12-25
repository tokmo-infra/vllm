# DS1214 · Mooncake 水位、回读与故障隔离

适用分支 ds1214-1219。参考 glm5.3-flash-1103 的 a90d4f96、cfe62d1f、6929559d（包括 P 端覆盖目录），按 Mooncake v0.3.14 重做。GLM 的 DFlash、KDA 检查点、Mooncake P→D 直传不适用于 DSpark/NIXL。DS 默认仍为 P 侧 Store、D 侧 NIXL；L2 共 1424 GiB，L3 仍关闭。未改 KV21 格式、缓存域、模型权重或专家排布。

|位置|问题和处理|
|---|---|
|Store Worker|写入 -200 时只补失败键，约 150 / 550 ms 两次探测，750 ms 窗口和 2 s 冷却；抢占后不补写。不把失败键记为已持久化。GET 必须逐键返回完整正字节数。|
|Store Scheduler|只跟踪实际发起的 Store 加载。启动配置 retry_missing_prefix=true，仅单 worker、异步加载。确认 -704 缺键时按首个缺口向下对齐，重查本地和更短的外部前缀一次；重新生成所有组的滑窗掩码。新命中仍需 GET 校验，不能直接认定外部页有效。首块缺失、二次失败、不可验证或超时仍可重算。|
|生命周期|移除取消任务的队列哈希引用；预取槽等队列项真正退出才释放。初始化或注册失败清理资源；关闭时不再等 5 秒就强制释放在途缓冲。|
|Master|按分配器实际占用计 L2 水位。净释放 ≤0.1% 时仅将 L2 扫描退避 32–512 ms。连续空间探测可选，采不到可靠样本不触发额外淘汰。下沉每次心跳最多取 4096 项，关闭时全量清理。|
|L3 owner|目录扫描与回读元数据锁拆开，写入发布与配额快照互斥，重复写跳过扫描；修复 staging 生命周期，完整读或范围读完成后再发布租约。|
|原生客户端|同一 owner 合批缺键只拆未发起传输的失败子组，最多追加 16 个子批。仅在 owner 预备 RPC 超时且尚未提交目标写入时可重试一次（≤8 键、≤128 MiB、原调用 <2.5 s、5 s 节流）。已发起 DMA 的超时不重放。|
|classic RDMA|部分提交、失败、超时或丢弃 Future 时必须确认分片和回调退休。60 秒传输期限外最多再等 5 秒，无法确认时终止受影响进程以免把仍可能被写入的页交回；这不是无中断恢复。未声明通用文件回读保护能力；Python 不会对无保护的 -800 盲重试。|

## 构建与启用

Python 由上级 context.sh 从已提交的 HEAD 取出。原生修复必须另行编译，旧镜像和单独重建 Python 层都不会自动更新 Master、owner、Store 绑定。固定上游 e1ea5d31bb5e46ff2df9f90e7c2fbaf52fcdee8c，pybind11 子模块 58c382a8e3d7081364d2f5c62e7f429f0412743b；不要套用 GLM 的二进制。准备好上游 C++、CUDA 13.2、ZMQ、GTest、Python 3.14 开发依赖，在干净的一次性工作区执行：

~~~bash
here=$PWD/tools/ds1214/mooncake
work=$(mktemp -d)
git clone --depth 1 --branch v0.3.14 --recurse-submodules https://github.com/kvcache-ai/Mooncake.git "$work/src"
bash "$here/build.sh" "$work/src" "$work/build"
# 在仅有回环和独立测试网卡、支持 io_uring 的隔离测试容器中运行
bash "$here/verify.sh" "$work/build"
~~~

构建目录 mooncake-store/src 下的 mooncake_master、mooncake_client 分别用于 Master 和 owner。mooncake-integration 下的 _store、engine 扩展及 mooncake-common 下的 libasio.so 要随同版本 wheel 和依赖一起打入统一 P/D 镜像，检查动态链接与 Python 实际加载路径。单独复制一个扩展或将 GLM 的 ABI3 包混入 CPython 3.14 环境不受支持。保留原镜像作回退，先在独立池做冷写、热读、达到水位及跨 P 重启回读验证，再考虑替换；回退需排空任务，不复用未退休的映射。

Master 保留原水位策略。只有确认实际对象大小时才设置 MC_EVICTION_FIT_REQUEST_BYTES；其余两项 MC_EVICTION_FIT_MIN_SLOTS=64、MC_EVICTION_FIT_CHECK_MS=1000 为默认值。不要照搬 GLM 的 30 MiB。开启 L3 时应同时核对 owner 配置、回读网卡、磁盘容量及独立目录。监控 EVICT-TRIGGER / EVICT-DONE（used_before、used_after、backoff_ms）、EVICT-FIT、load_get、save_put_retry 和最终命中；同时按请求对齐 TTFT、排队、重算量、TCP 重传和分层读延迟。

## 远程验证边界

- 83：隔离 CPU 运行 Store 单测，702 通过、7 跳过。离线 OPT 仅用配置，无权重；非 GPU 推理。
- 87：CUDA 版 Master、client、Store 和 engine 编译，原生水位/删除/回读/退休相关 71 项通过。包括暂停 L3 扫描时并发读、配额快照阻止过早发布、16 键中 1 键丢失、读取短包、超时和延迟回调。RDMA 用可控故障模拟。
- 87：256 MiB 独立内存段，95% 水位、10% 淘汰，64 KiB 写、16 KiB 固定热键读。19 轮淘汰，11200 次写、10195 次读都成功；压力前/压力阶段 GET P99 为 0.064/0.057 ms。这是小池单机 TCP（允许本地 memcpy）结果，压力阶段含两次淘汰间隙，不是逐次扫描窗口或模型 TTFT，不代表生产满池性能。
