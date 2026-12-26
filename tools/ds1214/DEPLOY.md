# DS4.1 Flash 1214｜P4 + 双机 D16 部署手册

适用范围：SM120 文本推理实验集群，1 台 P、2 台 D。**P、D0、D1 统一使用一次构建的同一份 vLLM 镜像**，用启动配置区分。Router 和侧车是独立 Dynamo 进程。性能背景见[调优复盘](README.md)。

## 1. 确认拓扑和产物

|节点|进程|资源与关键参数|
|---|---|---|
|P|预填充、P 侧车、Router、etcd、Mooncake master、4 段 L2|TP1 DP4 EP4；CPU Engram；0.977，24 序列，batch 2048，PIECEWISE 至 512，Cake 单块 1024；4×100 GiB L2|
|D0|解码主节点、D 侧车、4 段 L2|本机 8 卡，rank 0–7；GPU Engram；4×256 GiB L2|
|D1|解码从节点|本机 8 卡，rank 8–15，headless；不另注册侧车|

两台 D 组成**一个** TP1 DP16 EP16 实例。每卡 80 序列，batch 512，显存比例 0.98，K4 自适应，FULL_DECODE_ONLY 上限 400。主模型单次 224 行，草稿 400 行。实际验证行数看本卡当前批量。静态权重映射只用于 1214，关闭 EPLB 和权重热替换，不加 eager。服务名 `deepseek-v4.1-flash-1214`，最大上下文 1,048,576。配置上限不代表已做百万上下文压测。

使用同一提交构建 P/D。D 每卡 80 序列、K4、图上限 400，草稿内核、工作区和 JIT 缓存键 `draft_r400` 同步。高负载一般为 160 行；每卡至少 68 条且平均已计算上下文至少 65,536 时，目标放宽到 192 行。图宽仍受跨卡同步影响。P/D 都用紧凑 NVFP4（页距 67,584 字节），勿与旧布局混用。构建需含支持 `sm_120a` 的 NVCC。

以下示例是单组 P。四机实测用两台 P 各两组 DEP4，同一套双缓存亲和路由，L2 每台 P 400 GiB、每台 D 600 GiB，共 2,000 GiB，无 L3。`HCAS` 用于 NCCL，`KV_HCA` 单独指定 P→D 的 UCX 网卡；按机器实际 GID 和拓扑选择，不能照搬设备序号。

## 2. 构建或分发统一镜像

这是增量封装，依赖已有的 Linux x86_64 SM120 底图 `d17:nosync2`（本地 ID `sha256:a274ebcec26d197455e3fd135db9e98638b8e514b972e86cc13b34d9412496ba`）。底图含 vLLM `62ff14d72`、Python 3.14、Torch 2.14.0、CUDA 13.2.1、FlashInfer 0.7.7、NCCL 2.30.7、NIXL 1.5.2、Mooncake 0.3.14。普通上游镜像不等价。离线服务器可直接接收构建目录。示例从仓库根目录执行：

```bash
git switch ds1214-1219
# 在有 Rust 工具链、protoc 及依赖的 Linux 环境构建；也可直接复用下述已验二进制。
(cd rust && cargo build --locked --release -p vllm-cmd --bin vllm-rs --features native-tls-vendored)
export IMAGE=tokmo/vllm:ds1214-ep16-seq80-fast27-rebuild
CTX=$(mktemp -d)
bash tools/ds1214/context.sh "$CTX" "$PWD/rust/target/release/vllm-rs"
docker build --network none --build-arg BASE_IMAGE=d17:nosync2 -t "$IMAGE" "$CTX"
docker image inspect "$IMAGE" --format '{{.Id}}'
docker run --rm --network none "$IMAGE" --help
```

本次复用与 `fa55188` 中 runtime 改动一致的 Linux 二进制，SHA-256 为 `6737881bbca853d15b4afdc167efecebd254fcd3ae8508566ab0cab5da0dfa31`。第二个路径必填，防止误用底图旧 Rust 入口。构建脚本从 HEAD 提取全部 vLLM Python 源码、角色配置、联合专家表、入口和补丁。EP16 默认采用 Coding 优先、兼顾数学的混合专家排列。补丁应用失败应检查底图，不能跳过。镜像约 41.2 GB；优先在内网仓库按摘要分发，或在构建机执行：

```bash
export IMAGE=tokmo/vllm:ds1214-ep16-seq80-fast27-rebuild
# PEER 是预先确认的内网 SSH 目标，每台缺少镜像的节点执行一次。
set -o pipefail
docker save "$IMAGE" | ssh "$PEER" docker load
ssh "$PEER" docker image inspect "$IMAGE" --format '{{.Id}}'
```

三端核对本地 ID 及权重文件清单。重新构建产生不同 ID 时，从同一构建机分发。每台只读挂载同一套 safetensors 和索引到 `/model`，编译缓存使用容器内部可写层。不要把老的模型进程和新进程同时放在同一组 GPU 上。

## 3. 先启动发现和缓存

使用水位、L3 回读和 RDMA 修复前，先按 [Mooncake 原生构建与验证](mooncake/README.md) 更新配套组件。旧版 0.3.14 底图不含这些原生补丁。

1. 确认 GPU 空闲、内存足够、容器可访问 `/dev/infiniband`，用 `nvidia-smi topo -m`、`ibdev2netdev` 和 `show_gids` 确认网卡、RoCE v2 的 GID 3 和 TC 106 适配当前网络。确认双向 RDMA、内网 RPC、回包地址及动态端口可达。不能把一台机器上的 mlx5 编号直接复制到另一台。
2. P 上复用已验收的私网 etcd，或用独立数据目录启动单节点，监听 P 内网地址 52717，peer 仅回环 52718。检查 `etcdctl --endpoints="$ETCD_ENDPOINTS" endpoint health`。为本套服务指定唯一发现域。不要和未排空的服务共用注册名。
3. 在 P 启动独立 master。P 和 D0 分别启动四个存储客户端，逐个绑定本机对应 HCA 的 RDMA 地址。若复用现有八段，先核对目标 master 和容量，不重复启动。L2 共 1,424 GiB，无 L3。

```bash
# 在含 Mooncake 0.3.14 的运行环境中执行，服务分别托管。
mooncake_master --rpc_address="$P_IP" --rpc_port=58617 --rpc_thread_num=12 \
  --enable_http_metadata_server=true --http_metadata_server_host="$P_IP" \
  --http_metadata_server_port=19717 --metrics_host=127.0.0.1 --metrics_port=20717 \
  --enable_metric_reporting=true --enable_ha=false --default_kv_lease_ttl=60000 \
  --enable_offload=false

# i=0..3，每次设置对应的 SEG_IP、HCA（不含 :1）、GIB（P=100，D0=256）。
MC_TE_FILTERS="$HCA" MC_MAX_MR_SIZE=4294967296 MC_GID_INDEX=3 MC_IB_TC=106 mooncake_client --host="$SEG_IP:$((64110+i))" --port="$((64210+i))" \
  --master_server_address="$P_IP:58617" --metadata_server=P2PHANDSHAKE \
  --protocol=rdma --device_names="$HCA" --global_segment_size=$((GIB*1024**3)) \
  --local_buffer_size=0 --enable_offload=false --start_offload_rpc_server=false \
  --enable_http_server=false
```

## 4. 启动 P 和 D

在各机进入本仓库 `tools/ds1214`。按本机实际配置导出变量，地址必须使用 IPv4。下表只示意验收时的设备顺序。

|角色|NET_IF|HCAS|KV_HCA|额外变量|
|---|---|---|---|---|
|p|enp243s0f0np0|mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1|mlx5_6:1|P_GPUS=3,4,5,6|
|d0|ens72np0|mlx5_4:1,mlx5_5:1,mlx5_3:1,mlx5_2:1|mlx5_3:1|LOCAL_IP=D0_IP|
|d1|enp243s0f0np0|mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1|mlx5_6:1|LOCAL_IP 为从机地址，D0_IP 指主机|

```bash
# 先在各机设置 P_IP、D0_IP、LOCAL_IP、NET_IF、HCAS、KV_HCA、ROLE。
export P_IP D0_IP LOCAL_IP NET_IF HCAS KV_HCA ROLE
export MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1214
export IMAGE=tokmo/vllm:ds1214-ep16-seq80-fast27-rebuild
if [ "$ROLE" = p ]; then
  # 仅在确认四卡全部支持互访后使用 all_lsa；其他拓扑默认 all_gin。
  export DS1214_CAKE_TRANSPORT=all_lsa DS1214_FUSED_STAGE=1
  export P_GPUS=3,4,5,6
fi
docker run --rm --network none -e P_IP -e LOCAL_IP -e D0_IP -e NET_IF -e HCAS -e KV_HCA \
  -e DS1214_CAKE_TRANSPORT -e DS1214_FUSED_STAGE "$IMAGE" "$ROLE" --dry-run
python3 launch.py "$ROLE"          # 仅预览
python3 launch.py "$ROLE" --run    # 创建容器
docker logs --tail 80 "ds1214-$ROLE"
```

仅只读挂载模型权重。P 在容器内生成私有 L2 配置，master 为 P_IP:58617，设备名由 KV_HCA 去掉端口得到。无需外挂 store.json、代码补丁或编译缓存。P 可独立启动。D0 与 D1 紧接着启动，不要等 D0 就绪才启动 D1。每个模型容器内存 384 GiB、共享内存 64 GiB，不绑 CPU；D 每机必须恰好可见八卡。首启需编译五个 JIT 模块。D1 无独立 HTTP；在 P、D0 检查本机 `27417/health`、gRPC 27517，DP RPC 27617，NIXL 从 28700 起，P KV 事件回放 26817。检查全部 20 个 rank 已完成初始化。

`--kv-cache-dtype fp8` 是外层设置；`DS1214_KV_LAYOUT=fp4` 将主模型历史记录设为 288 B，滑窗与草稿保持紧凑 FP8，索引另存。NIXL push 使用 CUDA 直传、UCX，租约 120 秒。P 同时接 Mooncake。两端 `ds_kv21_abi` 和 P 的 `cache_prefix` 使用 `ds1214lab17-kv21-v1-fp4`，存储另加布局摘要。不要仅改一侧或删除布局检查。部署脚本用的是新变量名，不要继续依赖旧环境文件。

历史构建（不含此次 80/400 和紧凑 KV）：`tokmo/vllm:ds1214-1219-pd-mixed-1225`，镜像 ID `sha256:22721b72eb51caab3d572be871c05f87270135dfa99c74f675ad52f485b63dd7`。复用上文 Rust 二进制；检查角色参数使用 --dry-run，不代表已跑完整集群压测。

## 5. 侧车和 Router

独立 Dynamo 底图 ID `sha256:e2ae59c6b868adf4ccbc982f2c662c7935bebb240a15b70015c0914a91e02632`，使用 tokmo-dynamo 1f78163 的通用配置。Router、P 和 D 侧车使用同一份 wheel（实测 SHA-256：`0e1020403f3b0d16b1e35cd29bbfb6d2e681a8faad877008202193a79410a2a4`）。勿混用原实验包。

先启动 P 和 D0 的侧车，再启动 P 的 Router。下例在每个角色对应主机分别运行一次，`PART` 取 `prefill`、`decode`、`router`。设置 `WHEEL_DIR` 为对应的绝对目录，`RETURN_IP` 为 **P 机上 D0 能路由到的独立回包地址**，不是另一台机器的地址。`LOCAL_IP` 仍为本机 RPC 内网地址。三个进程使用相同 `NS`。

```bash
# Bash；先设置 PART、NS、P_IP、LOCAL_IP、WHEEL_DIR，Router 还要 RETURN_IP。
set -eu
DYN_IMAGE=sha256:e2ae59c6b868adf4ccbc982f2c662c7935bebb240a15b70015c0914a91e02632
sha256sum "$WHEEL_DIR"/*.whl
threads=16
fd=65535:524288
reply=$LOCAL_IP
port=32618
extra=()
case "$PART" in
  router)
    reply=$RETURN_IP
    port=32617
    extra=(-e DYN_PREFILL_ROUTER_MODE=kv
           -e DYN_TOKENIZER_SHARED_DIR=/dev/shm/segments
           -e DYN_TOKENIZER_SHARED_BYTES=25769803776 -e DYN_TOKENIZER_LOCAL_BYTES=1610612736
           -e DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS=60)
    argv=(-m dynamo.frontend --http-host 127.0.0.1 --http-port 31617
          --router-mode round-robin) ;;
  prefill|decode)
    argv=(-m dynamo.vllm.sidecar --grpc-endpoint 127.0.0.1:27517
          --grpc-startup-deadline-secs 3600 --namespace "$NS"
          --disaggregation-mode "$PART" --dyn-reasoning-parser deepseek_v41
          --dyn-tool-call-parser deepseek_v41 --answer-stop-sequence '</think>')
    if [ "$PART" = prefill ]; then
      fd=1048576:1048576
      extra=(-e DYN_VLLM_NIXL_PUSH=1)
      argv+=(--component prefill)
    else
      threads=8
      extra=(-e DYN_VLLM_DP_ROUND_ROBIN=1)
    fi ;;
  *) exit 2 ;;
esac
docker run -d --name "ds1214-$PART" --network host --memory 32g --shm-size 25g \
  --ulimit "nofile=$fd" -v "$MODEL_DIR:/model:ro" -v "$WHEEL_DIR:/wheel:ro" \
  -e ETCD_ENDPOINTS="http://$P_IP:52717" -e DYN_NAMESPACE="$NS" \
  -e DYN_DISCOVERY_BACKEND=etcd -e DYN_SELF_HOST_METADATA=0 \
  -e DYN_TCP_RPC_HOST="$LOCAL_IP" -e DYN_TCP_RESPONSE_STREAM_HOST="$reply" \
  -e DYN_REQUEST_PLANE=tcp -e DYN_EVENT_PLANE=zmq -e DYN_LOG=info \
  -e DYN_SYSTEM_HOST=127.0.0.1 -e DYN_SYSTEM_PORT="$port" \
  -e DYN_TCP_MAX_MESSAGE_SIZE=134217728 -e DYN_TCP_REQUEST_TIMEOUT=120 \
  -e DYN_TOKENIZER=fastokens -e DYN_TOKENIZER_CACHE=1 -e DYN_ROUTER_TEMPERATURE=0 \
  -e DYN_RUNTIME_NUM_WORKER_THREADS="$threads" -e TOKIO_WORKER_THREADS="$threads" \
  -e RAYON_NUM_THREADS="$threads" "${extra[@]}" --entrypoint bash "$DYN_IMAGE" -ec \
  'UV_COMPILE_BYTECODE=0 uv pip install --system --no-deps --break-system-packages --no-index --reinstall /wheel/*.whl; exec python3 "$@"' entry "${argv[@]}"
```

Router 本机端口 31617，监控 32617；侧车监控 32618。P 侧车负责 transfer_id，D 侧车负责轮转。Router 的路由温度 0 **不改模型采样温度**。分词缓存按 12 卡预算：共享 24 GiB、私有 1.5 GiB，按需使用，不能跨独立 tmpfs 共享。增加共享容量时同步核对容器 shm 上限。

## 6. 接流前检查与回退

```bash
curl -fsS http://127.0.0.1:27417/health
curl -fsS http://127.0.0.1:31617/v1/models
curl -fsS -N http://127.0.0.1:31617/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"只回答 127+52 的结果"}],"thinking":{"type":"disabled"},"temperature":0.1,"max_tokens":64,"stream":true}'
```

1. 在 P、D0 分别检查引擎健康，后两条在 P 运行。确认正文 179、正常停止和流结束。核对注册域只含目标实例、D 两机各 8 rank、L2 八段齐全、NIXL 无布局错误。按每卡启动报告相加，D 池目标 ≥2 亿 token，历史参考 217,624,752。
2. 先小批预热，再让 P 四卡各处理 64 条合成输入，换相邻 rank 重读，核验外部命中与重复前缀。历史跨卡探针命中 8,192。不能只看 HTTP 200。新部署要重做算术、停止原因、SSE、KV 命中和多档长输出，确认无 OOM、抢占、提前结束与持续队列后再接入。
3. 从 C32、128、256、512 逐步到 769、960、997、1024。高并发每条 2048、温度 0.1、seed 42，至少两个题序。C1024 同一时刻需 16 卡各 64 条，否则检查 FD、注册及调度。观察 TTFT、TPOT、分块 P99 和 TCP 重传，不以瞬时峰值验收。
4. 仅回包异常：排空 Router，重建 Router 时让 `RETURN_IP` 回到 P 的 RPC 地址；不重启模型。模型异常：先停新请求，确认在途和队列均为零，再依次停侧车、两台 D 和 P。成组恢复旧镜像、原启动参数及其原挂载；不得只切一台 D。布局变化时一起恢复握手标识和缓存前缀，不清空共享 L2。若 0.98 OOM，双 D 同步减至 0.97 后重验容量。

**第 27 轮验证范围**：整理版 `tokmo/vllm:ds1214-1219-485a413` 在 88 离线构建，未发布镜像仓库，验证 Cake/nosync 注册。在相同底图的独立 SM120 卡上比对从该镜像抽取的融合实现，六种尺寸的四类输出逐位相同。完整 TTFT 和跨卡命中来自实验镜像，未用整理版重启集群重测。可设 `DS1214_FUSED_STAGE=0` 重建 P 关闭融合。启动后先预热 P/D 链路，再以独立前缀走 16K 长输入预热。完整回退需同时还原镜像和启动配置。
