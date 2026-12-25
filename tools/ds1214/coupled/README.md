# DS1214 · 81/83 双机耦合 EP16

2026-12-25 验证。两台各 8 张 RTX 6000D，81 对外提供本机 HTTP 入口，83 为 headless。两台均在同一执行组内处理输入和生成。无需独立 Router、P→D NIXL 或 SSD。仅只读挂载 /model。不要将这里的镜像、策略文件与上级目录的分离版混用。

|项|实际配置|
|---|---|
|推理镜像|tokmo/vllm:ds1214-ep16-mixed-1225 · sha256:ce730fe6cb5227b40aeed2fd7690439ff74e81a4ac447c40c7b57e4e2774b6ed|
|基础镜像和独立 Mooncake|d17:pd27b · sha256:6e0e3e3ab905e523fcc4259a03551779a3966e071b338ba508cbdf7064484031|
|并行|TP1，DP16，local 8，EP16，81 负责 0–7，83 负责 8–15|
|每卡|72 seq，512 batch tokens，0.98，最大上下文 1,048,576，GPU Engram|
|投机与图|DSpark K4 自适应，policy 45 / choice 0，FULL_DECODE_ONLY，35 档至 360，详见 cfg/serve.sh|
|KV|CLI fp8，KV21 fp4 历史布局，FP8 索引器；日志 13,508,978 tokens/rank。L2 4×100 GiB/主机，SSD 关闭。默认不连续回写生成阶段 KV。|
|通信|enp243s0f0np0，mlx5_4–7:1，GID 3，RoCE v2，TC 106；两端按本机 GID 配置，勿照搬其他主机编号。|

## 部署和复核

以下在本目录以有 Docker 权限的账户执行。已部署的两台不要重复启动。先核对 nvidia-smi topo -m、rdma link、ip -br a 与 GID，确认 GPU 空闲、nvidia_peermem 与当前内核匹配。不要在运行期间 docker update 修改设备权限。存储进程使用 NVIDIA 运行时引入 libcuda，但隐藏计算卡，只注册主存。NUMA 查询可能返回 EPERM，可从宿主机 /proc/PID/numa_maps 检查实际分布，本次有跨 NUMA 页。勿使用 privileged 绕过。

~~~bash
# 双机并行执行，83 把 h 改为 83
h=81
bash run.sh "$h" probe
docker wait c25-probe
docker logs c25-probe
# 确认每台 OPEN_OK 18、8 个 GIN_OK，退出码都是 0，再移除探针
docker rm c25-probe
# 仅 81 启动 master
if [[ $h = 81 ]]; then bash run.sh 81 master; fi
# 两台都等 master 就绪后执行
for i in 0 1 2 3; do bash run.sh "$h" owner "$i"; done
# 81 检查 master_total_capacity_bytes = 858993459200，8 个 segment，L3 为零
if [[ $h = 81 ]]; then curl -fsS http://127.0.0.1:20717/metrics | grep -E '^(master_total_capacity_bytes|segment_total_capacity_bytes)'; fi
# 两台并行启动
bash run.sh "$h" serve
docker exec -i c25-ds1214 sha256sum --quiet -c - < runtime.sha256
# 服务就绪后仅 81 执行
curl -fsS http://127.0.0.1:27417/v1/models
python3 smoke.py
~~~

## 镜像与源码的关系

本目录是耦合版构建上下文。site/ 下 24 个 vLLM 文件、4 个 FlashInfer 文件直接覆盖到 site-packages，lab/ 保存实际 JIT 源码及专家布局，cfg/ 和 test23/ 直接打包。保留现网镜像源码原字节（包括原有空行），便于查验。attention/ 是 att68.so 的源码。预编译 att68.so、layout57.npz 和 vllm-rs 取自固定 ID 的基础镜像，未重复入库。runtime.sha256 校验 4,382 项，包含镜像全部 4,350 个 vLLM Python 文件及上述运行依赖，不涵盖驱动、所有系统库或可变编译缓存。

重建：本机先导入上述 d17:pd27b，执行 bash build.sh。可选在 seeds/.cache 和 seeds/.tilelang 放经验证的同版 JIT 缓存；留空则首次启动自行编译。两端分发同一份重建镜像，指定 COUPLED_IMAGE=ds1214:rebuild 以及 COUPLED_ID（构建机 docker image inspect ds1214:rebuild --format '{{.Id}}' 的完整结果）。重建层 ID 可不同，源码校验必须通过。无需从宿主机挂载补丁、策略、JIT、日志目录或配置。

81 本机访问 127.0.0.1:27417/v1；工作站运行 ssh -N -L 27417:127.0.0.1:27417 p6kd-81。smoke.py 指定 rank 1 写入、rank 9 读取，查 external_kv_transfer 增量。一次实测 9,247 输入、2 输出，冷请求 2.189 秒，跨机读 9,216 tokens 后 0.213 秒。该数据不代表并发吞吐。
## Coding 优先的混合专家表（12 月 25 日）

采用历史 joint29 表（SHA-256 9bca70f825dec4bf472ee13b6432b6a300216a7f0d8eec918b228a9f61e3aa08）。按 SWE 和数学分别统计热度，取两者的最大值来分配专家副本。40 层，每层 384 个逻辑专家加 128 个副本，16 卡每卡 32 槽。无需识别请求语言或业务类型。替换前后 4,382 项中仅 /lab/planE.json 和 rep18.py 两个文件变化。原版 f8051c2 保留为回滚基线，切换前先排空请求，两端整组切换，不能混用。

|整批 Decode tok/s|81/83 原表|81/83 混合|历史 84 P + 83/88 D 混合|
|---|---:|---:|---:|
|SWE C512|18,109|20,178|20,915|
|SWE C1024|20,501|23,397|25,948|
|SWE C1024 原始建连复测（第二组前缀）|未跑|24,670|26,068|
|数学热 C641，输出 1024|20,614|21,026|无同表记录|
|数学热 C1024|26,290|25,605|26,151|

除 C641 外固定输出 2048，温度 0.1、seed 42、最大思考，SWE 32 题循环、独立前缀、无输入命中。数学 128 题循环，约 82% 命中；C1024 混合版与历史均偏移 64，81/83 原表偏移 0。计算 C × (输出长度 − 1) / (最后末字 − 最早首字)。历史有独立 P 与 Router，此处两台同时做 P 和 D，不能把差距全归因于专家布局。首波混合 C641 突发建连 11/641 重置，未计分；除单列复测外，表中混合版预建连接后同时发送请求体。C1024 SWE 满载块间隔中位数 81.07 ms，历史 81.93 ms；P95 99.99 vs 88.48 ms。最后一条发出首字时平均已生成 52 vs 103 个流式块，混排期及尾延迟仍有差距。块间隔不是单 token 时间。未评测答题质量。

使用原脚本和第二组前缀 rep29S45w0 再测，1024 条全部返回 2048 tokens，TTFT 均值 6.668 秒、单流 27.99 tok/s、TPOT P50/P95 36.25/39.82 ms，满载块间隔中位 80.86 ms，历史为 81.73 ms。两次 C1024 吞吐均值 24,033，历史 26,008，低约 7.6%。
