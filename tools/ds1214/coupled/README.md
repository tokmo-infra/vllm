# DS1214 · 81/83 双机耦合 EP16

2026-12-25 验证。两台各 8 张 RTX 6000D，81 对外提供本机 HTTP 入口，83 为 headless。两台均在同一执行组内处理输入和生成。无需独立 Router、P→D NIXL 或 SSD。仅只读挂载 /model。不要将这里的镜像、策略文件与上级目录的分离版混用。

|项|实际配置|
|---|---|
|推理镜像|tokmo/vllm:ds1214-ep16-coupled-1225 · sha256:9121ad2431ec21bb83dfe1f5c1447f05873fd572b67afc9119923f98240052a1|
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
