# 85/86 基础服务部署片段

此片段对应 2026-11-30 用户完成 Router 健康策略切换后的现场。它只负责宿主依赖、Mooncake master、两个 store 和 Router。引擎入口、引擎镜像、模型权重核验与启动由主归档说明负责。

| 主机 | 容器角色 | 配置 |
| --- | --- | --- |
| 86 | master | RPC 61741、metadata 绑定 11.1.0.86:61742、metrics 61743；4 GiB RAM、8 GiB memory+swap；local_first，开启驱逐时 offload |
| 85 | store-p | 11.1.0.85:61744、health 61745，650 GiB 共享段 |
| 86 | store-d1 | 11.1.0.86:61744、health 61745，750 GiB 共享段 |
| 85 | Router | API 11.1.0.85:28300；指标仅 127.0.0.1:28301；cache_aware / round_robin；健康参数 interval/timeout/failure/success 为 2/1/2/5 |

两个 store 都使用 host IPC、RDMA、832 GiB 容器内存上限、无额外 swap、2 TB（十进制）L3 桶存储上限。Router 没有 Docker memory/swap、cpuset-mems 或 ulimit 覆盖。这是切换后容器的实际值。镜像按完整 SHA256 ID 启动并设置 pull=never；不需要沿用旧 tag。

**空目录恢复顺序。** 以下命令只供操作者在停放后的目标机或新机器执行。本次归档只读取了现场，未执行安装或启动命令。

1. 在预定的 Linux amd64 宿主准备本地 Docker、Python 3.9+、ip/ss/findmnt、NVIDIA 驱动、RDMA 设备、足够的宿主 RAM 和 L3 独立挂载。保持 deploy.env 的 85/86 IP、ens86np0、HCA 映射和 GID 3；脚本在宿主检查接口，store 另检查四个 HCA port 1 ACTIVE、GID 3 为 RoCE v2。libcuda 要解析到归档记录的 620.73.04 文件。/data 的 L3 文件系统需可用 **2,000,000,000,000 字节加 200 GiB**，这是空目录启动门槛；脚本拒绝接管留有旧数据的目录。预置 tokmo-bench 组；脚本可创建 root:tokmo-bench 的 /data/l3（2775）和该服务的 L3 子目录（2700）。容器名和端口不得已占用。
2. 从正式归档独立目录 infra-images/ 载入镜像：85 载入 mooncake 和 router，86 只载入 mooncake。先做整文件 SHA256 校验。见该目录 README.md。
3. 在两台机器分别把本 infra/ 放到受信任的宿主路径，以 root 从秘密管理器分发**同一份** 64 位小写十六进制引擎密钥。通过 stdin 交给脚本，密钥不进入 argv、归档或输出；已有文件不会覆盖。下面假设秘密管理器已把密钥放到本机 root-only 的 /run/secrets/glm53-engine-key；按实际交付方式替换该路径。不要分两次各自生成密钥。

   ~~~bash
   # 85: NODE=p；86: NODE=d1。以 root 在本 infra/ 中执行。
   umask 077
   ./infra.py install-key --node "$NODE" < /run/secrets/glm53-engine-key
   ./infra.py init-host --node "$NODE"
   ~~~

   init-host 将本包 deploy.env 安装到 /data/services/glm53flash-1p1d-8586/deploy.env，并安装同一目录下 peerfix-r6/numa_wrapper.sh；同内容可重复执行，有异内容时退出。迁移旧宿主若有旧文件，须由操作者先移走，脚本不会覆盖。引擎的 NUMA 绑定目的路径 P/D 不同，照引擎入口处理。脚本创建本机编译缓存空目录，首次编译可能较慢。/dev/shm 的 tokenizer/epoch 每台独立生成，文件 root:root 0600；85 的两个 P 共用本机 epoch，86 的 D 使用 86 自己的 epoch。不要复制旧 epoch 或 segments.db。重启宿主后 /dev/shm 为空时，在引擎启动前再次执行 init-host。
4. 先起 86 master，再起两个 store；相应的 start 子命令会等本服务的 HTTP readiness。然后执行主归档的引擎启动流程和就绪检查，最后起 85 Router。

   ~~~bash
   # 86
   sudo ./infra.py start --node d1 --service master
   sudo ./infra.py start --node d1 --service store-d1
   # 85
   sudo ./infra.py start --node p --service store-p
   # 主归档的三套引擎都 ready 之后，在 85 执行
   sudo ./infra.py start --node p --service router
   ~~~

启动只使用本地 Docker socket，不会拉镜像、删除、停放或替换容器；失败只报错，保留现场供操作者检查。Router 为与现场一致仍用 OPENAI_API_KEY 容器环境，具有 Docker 管理权限的人可读取它，勿保存原始 docker inspect 或在认证命令中启用 shell trace。旧 L3、在途请求和引擎内存状态不包含在镜像里。

**只读核对。** 在工作站执行 ./infra.py render --node p 或 --node d1（无需 Docker，不读密钥），与留档的 render-85.json、render-86.json 对比。已配置 p6kd-85/86 SSH 的工作站可执行 ./infra.py check-ssh；它把公开的验证脚本送进两台机器的 Python stdin，只读取本机 inspect 和宿主依赖，未登录容器、未访问健康端点、未写远端。密钥仅做宿主内部匹配和跨主机临时挑战比对，报告只保留通过与否；epoch 也不保留值。live-verify.json 是实际取证，包含 Router 新容器启动时间和四容器检查字段。冷启动和 docker load 未在生产宿主执行。
