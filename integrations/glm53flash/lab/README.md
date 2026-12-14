# GLM-5.3-Flash 调优实验室

以 C300 余量回填的 P overlay 为准。实验栈加载一次模型，在请求波次之间切换单请求阈值、均分和双请求回填策略。默认部署不导入本目录。调参不重启 GPU Worker，也不重建 CUDA Graph、Mooncake 或 D。

按改动范围选最小动作：

| 改动 | 操作 | 保留什么 |
| --- | --- | --- |
| P 阈值、双请求余量规划函数 | control 热切换 | 全进程 |
| API 解析、渲染、HTTP 中间件代码 | resident + restart，换 API PID | EngineCore、GPU Worker、模型、图、P/D 交接 |
| Mooncake Store 查找策略 | swap store | 原连接、注册内存、租约和缓存 |
| TP1 BF16 输出投影 | swap gpu，局部重抓 | 主图、网络和其余模型 |
| 更换整个 P 进程组 | handoff，预先另起一组 P | 独立 D 与共享的外部 KV |
| 主模型 FULL 桶内的同接口算子、共享专家流顺序 | swap graph，重抓指定桶或切已有图 | 原图、权重、KV、EP 通信组、草稿图 |
| 超过启动预算、KV 布局、换通信后端、改变专家分片 | 完整重启 | 仅兼容的磁盘缓存和可选启动计划 |

## DEP16 主图快速迭代

先按下文启动 resident 与 LabWorker。实验者只需要在两个宿主的 planners 目录放同一份受信任的插件，随后在主机发命令。以下均从 lab 目录执行。用 status 的 buckets 选形状，单位为每 rank 的 **padded tokens** 而非全局并发。K5 本次 C32 走 6、12；其他流量按实测重选。

~~~bash
# 两机分别安装，核对输出摘要一致，不要覆盖旧文件。
src=examples/mla_projection.py
sha=$(sha256sum "$src" | cut -d' ' -f1)
echo "$sha"
install -m444 "$src" "planners/$sha.py"

# 只在主机操作，默认 C32 冷→热，切到新图后验证实际回放，最后退回基线。
python -m glm_lab.swap --root ctrlWide graph
python -m glm_lab.graph_check --root ctrlWide --url http://HEAD_IP:28773/v1/chat/completions \
  --key-file /auth --out trial.json "$sha:6,12"

# 可在两轮之间反复切换，不重抓；要装下一份代码再 drop。
python -m glm_lab.swap --root ctrlWide graph "$sha:6,12"
python -m glm_lab.swap --root ctrlWide graph baseline
python -m glm_lab.swap --root ctrlWide graph drop
~~~

用 examples/shared_path.py 的 SERIAL=True 作为共享专家串行对照，改成 False 后另算摘要，检查各桶的 main/aux 次数。examples/shared_activation.py 拆开原有 clamp 融合，演示替换共享专家的激活；examples/mla_projection.py 切换 TP1 BF16 查询投影。它们是验证入口，不是更快的默认配置。辅助流被抓进图不等于已经量出通信与计算重叠时长。

插件约定：prepare(model, sizes) 返回带 signature 与 install() 上下文的计划。准备期只做本地校验，禁止集合通信、永久改权重或替换注册缓存。各 rank 核对签名和描述符后才集体抓图。install 只在预热和抓图期间生效，退出须还原 Python 方法；返回按 token 数索引的实际捕获计数。保留原图与最多一套备选，单次 1–8 个已有 FULL 桶，独立池、沿用隐藏状态和辅助输出地址。drop 等 GPU 完成后释放备选引用。提交只替换目标图表，其他形状、PIECEWISE、eager 和草稿图不变。回放多一个 CPU 计数，无新设备同步；抓图时有预热、同步与额外显存占用。

只用于隔离实验。不要在请求执行中切换；准备不一致全组丢弃，开始执行分布式抓图以后的异常按不确定处理，必须重启实验组。2 GiB 空闲检查只是下限。不得用它跨 ABI 更改通信、虚构命中、放开 EP/DBO/LoRA 或任意改 NVFP4 记录格式。graph_check 只测覆盖、回答和缓存复用，不拿冷/热两波直接比较速度。

## 热更新与回退

仅在独占、可信的测试环境使用。先按下方「接入一次」与 resident 方式启动。GPU 热换另加 --worker-extension-cls glm_lab.gpu.LabWorker。各宿主均安装完全相同的受信任插件到只读挂载的源目录；SHA 只做内容校验，不是沙箱。不要放入未审查代码。

~~~bash
for f in examples/lm_head.py examples/short_lookup.py; do
  install -m444 "$f" "planners/$(sha256sum "$f" | cut -d' ' -f1).py"
done
python -m glm_lab.swap --root ctrl store "$(sha256sum examples/short_lookup.py | cut -d' ' -f1)"
python -m glm_lab.swap --root ctrl gpu "$(sha256sum examples/lm_head.py | cut -d' ' -f1)"
# 发实验请求后查各 rank 的调用、回放与回退，不要把安装成功当覆盖。
python -m glm_lab.swap --root ctrl store
python -m glm_lab.swap --root ctrl gpu
python -m glm_lab.swap --root ctrl gpu baseline
python -m glm_lab.swap --root ctrl store baseline
~~~

- 每次操作先暂停 HTTP 接收，已有流时拒绝。等待引擎尾部清理最多 3 秒（不含 RPC 自身耗时），再按 rank 校验身份、准备、提交。准备失败且全组确认丢弃时恢复；提交不明或不一致时拒绝继续，重启整组。不要并行送流或用多个控制器。变更仅驻留内存，完整重启回基线。
- Store 只允许决定跳过外部查找，不能造命中或换传输层。示例仅跳过没有本地命中且不足 1024 tokens 的请求，不干预已有 load_specs。若启用异步预取，跳过查找不等于省掉预取。
- GPU 只换主模型采样前的 compute_sample_logits，非 TP1、LoRA、分片或带缩放等不兼容配置拒绝。分别抓 1/2/3/4/6 行，一图两次换值，逐元素与原方法对照。其他形状回原方法。抓图和数值验收有同步，回放路径有输入复制和输出 clone，**不是吞吐优化**。不要在插件内加入集合通信、改权重或改 KV。

## 双机 Wide EP / DEP16

两机 GLM_LAB_WIDE=1，单 API 内部负载均衡，mp、TP1、PP1、EP、K5，两机都启动 resident，参数在原 P 模板基础上替换，不要重复传参。使用专用可信网络，ZMQ 监听不暴露公网。每机分配独立私有控制目录和本机网卡，指向同一个实验 Store。

~~~bash
# 两机共同参数，HEAD_IP 为主机内网地址；从机另加第二行，主机 --api-server-count 1
--data-parallel-size 16 --data-parallel-size-local 8 --data-parallel-address HEAD_IP --data-parallel-rpc-port 29950 --enable-expert-parallel --enable-ep-weight-filter
--headless --data-parallel-start-rank 8 --api-server-count 0
# 在主机控制目录切调度器；仅 Wide 使用 planner，单机仍用 control。
python -m glm_lab.swap --root ctrlWide planner fixed:512
python -m glm_lab.swap --root ctrlWide planner baseline
# 从实验室目录，直接走合并 P 的 HTTP 接口，不使用独立 D 和生产路由。
python -m glm_lab.wide_check --root ctrlWide --key-file /auth --url http://HEAD_IP:28773/v1/chat/completions --out wide.json
~~~

入口切换依靠原有引擎与 TCP 重连，非弹性 EP。不能单独杀掉某个 NCCL rank 再让其他 15 个继续。换 API 前的准备时间与中断时间分开看。验证器测试短请求、长前缀、换 PID 后热命中及还原，任一 rank 未触发或回退均拒绝。

## GPU 恢复的两种边界

1. 真服务热备：预先拉起两个独立的 P 组（独立 GPU、engine_id、bootstrap 端口、控制目录），各自一套本机测试 Router，共用 D 与 Store。实验客户端执行下面命令；检查备用回答、旧组冷前缀、新组每 rank 外部复用及回答。成功后客户端用 ctrl/router.port 的端口，调度控制目录改用 ctrlB；失败回写旧端口。仅切本地实验客户端，不转移在途请求、不改公网入口、不自动停旧组。计时不含双份资源准备和停止旧容器。

~~~bash
python -m glm_lab.handoff --root ctrl --spare ctrlB --size 4 --old 18319 --new 18320 --key-file /auth
~~~

1. GPU 状态实验：隔离容器内执行 python -m glm_lab.process /model --gpus 1 或 --gpus 8，仅暴露相应数量的空闲 GPU。直接使用本分支的 CudaProcessCheckpoint，仅挂起自己创建的进程。8 卡模式把全部 safetensors 文件按序轮分到显存，另在每卡执行真实 lm_head 图；主机需能容纳全部检查点。抽样校验各文件，校验两组完整投影输出。另计销毁子进程并重新载入的时间。**不执行整模推理**，不含 NCCL、IPC 或 RDMA 句柄；保留原生执行器对 EP、DP 和外部传输的限制。

## API 进程秒级切换

仅用于独占实验。使用下面「接入一次」的挂载、参数和环境，单 HTTP API、内部 DP、mp 后端。直接安装本分支时，将 vllm serve 换成 python -B -m glm_lab.resident serve。旧 C300 P 镜像可免重建：额外挂载本分支 vllm/v1/engine/core.py、vllm/v1/worker/startup_plan.py 与本目录 start-c300.sh 到 /opt/lab/ 下同名文件（只读），以 bash /opt/lab/start-c300.sh 为入口，保留 serve 和其余参数。脚本先做原镜像校验，再建立临时源码视图，不覆盖安装目录；建议使用一次性容器或临时 /tmp。

~~~bash
# 从本目录运行；修改 API 侧代码后再 prepare，旧进程此时仍在服务。
.venv/bin/python -m glm_lab.restart --root ctrl prepare
# 暂停本轮送流，待在途结束后切换；带 Router 参数会实测首个 OK。
.venv/bin/python -m glm_lab.restart --root ctrl switch --port 18319 --key-file /auth
# 也可直接计入整个新进程创建、预热和切换过程：
.venv/bin/python -m glm_lab.restart --root ctrl restart --port 18319 --key-file /auth
~~~

- prepare 用 spawn 加载新进程的 Python、配置、分词器和多模态预热，不接管监听。要调试中间件，可预先指定 --middleware 包名.类名 并将受信任的源码目录挂到 PYTHONPATH，修改后用新进程重新导入。不要在准备过程中改源码。支持 status 或 discard；准备失败不终止旧 API。
- switch 只在 HTTP（含 SSE）无在途且全部 P rank 空闲时执行。旧进程退出后，新进程接管相同的监听描述符。EngineCore 在本机 IPC 重连握手后重发各自的真实初始化响应。控制器复核健康和 rank 实例、策略；可选真实回答另计。切换期间可能返回 503 或等待；旧进程退出后的故障需要停止实验、恢复代码后重启，不做自动重放。此工具不是线上无损滚动更新。
- 准备与切换要分开看：switch_to_health_s 不含 prepare；要比较从改完代码开始的总耗时，用 restart 的 total_to_health_s 和 total_to_ok_s。API 进程的指标、渲染缓存会重置，不可跨 PID 对指标求差。不要通过此入口改引擎、协议、GPU 代码或模型结构。不能恢复已退出的 GPU 进程。
- 可选 VLLM_ENABLE_STARTUP_PLAN=1，持久化 VLLM_CACHE_ROOT。首次完整初始化后按 DP、TP、显存预算等保存计划，再次完整重启满足条件才复用。仍需加载权重、profile_run 和真实抓图。分隔不同镜像、驱动和编译参数的缓存，参见下文。默认关闭。

## 接入一次

仅用于隔离的单机 P 副本（异步调度、PP1、本机全部 DP、Mooncake producer）。P 的总预算在启动时固定，示例为 1536。使用带 _plan_fcfs_prefill 的 store-lifecycle P overlay，不能用顶层 scheduler.py 代替。入口保持原 activate.py 校验，在容器中追加以下设置：

~~~text
本目录/glm_lab   -> /opt/lab/glm_lab:ro
可信策略目录       -> /opt/lab/planners:ro
本副本私有目录     -> /run/glmlab:rw       (0700，与 EngineCore 同 UID)
PYTHONPATH 原值后追加 :/opt/lab
GLM_LAB_CONTROL=/run/glmlab
GLM_LAB_PLANNERS=/opt/lab/planners
vllm serve 原参数追加 --scheduler-cls glm_lab.scheduler.LabScheduler
~~~

在控制端从本目录执行。以下 ctrl 与容器内 /run/glmlab 是同一宿主目录，使用本地文件系统，勿跨实例共用。示例假定已用 uv 创建 .venv。控制器只用标准库。

~~~bash
.venv/bin/python -m glm_lab.control --root ctrl --ranks 4
.venv/bin/python -m glm_lab.control --root ctrl --ranks 4 adaptive:512
.venv/bin/python -m glm_lab.control --root ctrl --ranks 4 rollback
.venv/bin/python -m glm_lab.control --root ctrl --ranks 4 baseline
~~~

- baseline 恢复启动配置及原始方法；rollback 交换当前和上一个策略。
- fixed:512 关闭均分与回填；adaptive:512 保留原生均分，不回填；backfill:512 使用原生均分和 C300 回填。单请求仍按原生逻辑放开上限。阈值不能超过启动预算。
- SHA256:512 从受信任的只读挂载加载新 Python 双请求规划函数，示例见 [conservative.py](examples/conservative.py)。只替换 P 的双请求计划；KV、draft、页对齐和执行仍由原调度器负责。

~~~bash
sha=$(shasum -a 256 examples/conservative.py | cut -d' ' -f1)
install -m 0444 examples/conservative.py "planners/$sha.py"
.venv/bin/python -m glm_lab.control --root ctrl --ranks 4 "$sha:512"
~~~

策略文件作为可信代码在 EngineCore 执行，校验摘要只防文件漂移，不是沙箱。只放已审查、无导入副作用的同步函数，不写调度状态。方法签名为 plan(self, tokens, inputs, draft_slots, fair)，返回原生 grants 或 None。启动时恢复 active.json；保留当前和回退策略文件。要从出错的插件冷恢复，停该实验 P 后改用空控制目录和 baseline。

## 快速筛选

在本机独占测试 Router 上，先用默认模式检查答案 OK、stop、完整 SSE、usage 和缓存命中，再用定长模式筛选。每次指定新输出目录。参数中的端口与地址替换为本机实验值。

~~~bash
.venv/bin/python -m glm_lab.screen --root ctrl --ranks 4 --port 18319 \
  --key-file /auth --out runs/answer --concurrency 8 baseline adaptive:512

.venv/bin/python -m glm_lab.screen --root ctrl --ranks 4 --port 18319 \
  --key-file /auth --out runs/quick --concurrency 32 --prefix 32768 \
  --p-metrics http://P_HOST:28673/metrics --fixed --output 64 --shared-prefix \
  baseline fixed:512 adaptive:512 backfill:256 baseline
~~~

默认每策略独立冷预热。--shared-prefix 只预热一次，每条请求按 slot 复用前缀，每轮改变增量首字母，逐条核实没有命中上轮增量。--fixed 固定生成长度，可能只有思考 token，只核验协议、首 token 和长度。默认热请求每条追加约 1K、2K 或 3K；--trace 接收 JSON 数组，例如 [[32768,1024],[143360,2048]]（并发设为 2）。这是闭环长度回放，不重现生产到达时间、答案分布或 C300 的 D 端压力。

report.json 记录每轮 rank、实例标识、切换时间、逐请求首模型 token 和首正文时间、缓存及吞吐。传入 P 指标时按 rank 采样波前后计数，校验请求数、总输入、命中，以及混合模型由 D 重算最后一个 token 的 N−1 关系。客户端未命中量与 P 实算分列，均除以整波墙钟时间，不充当裸 kernel 速度。

以第一轮为对照：P50、配对中位差均改善超过 3%，P95、整波时间回退不超过 3%，输出量偏差和输出吞吐损失不超过 5% 才进入反向短测候选。输入或命中不齐不配对。只读最终 shortlist；首尾基线 P50 或整波漂移超过 5%、计数不符、本地命中占比跨度超过 5 个百分点时撤销推荐。没有 --p-metrics 时无法区分本地和外部命中。样本小，筛选不代表上线采纳。

## 切换与恢复

控制器走本机 Unix socket。每个 rank 持有生命周期锁，启动时仅在取得该锁后清掉失效 socket。所有 rank 都须空闲（包括延迟释放的请求和待发工作），先准备、再通过同一文件系统的原子重命名决定提交。断连后以 active.json 为准。控制器收到全部相同版本、原实例的确认才返回成功；异常退出后先用无参数策略查询状态。只有接收新请求时增加一次本进程互斥，不在 schedule 或 GPU 热路径轮询。独占测试流量；外部调用方须先停止送流。切换未改变 P/D 的传输协议，单独硬重启 P 后须关注 D 的旧地址。

--settle 2 可用于异步 Store 发布较慢的环境，冷预热完成后额外等两秒，单独记账。热请求实际命中不符仍中止。失败不重放，保留部分报告，正常和异常退出均尝试恢复进入前的策略；必须检查 restored。控制进程崩溃、网络异常或仍有在途时检查各 rank 状态，排空后手动切回 baseline。

## 编译缓存

已有固定镜像及编译缓存可直接沿用。新实验环境可用以下命令生成持久目录。runtime.json 由部署方提供，记录固定的编译选项、拓扑、预算、Graph 档位、外部算子和补丁版本；不要放凭据、运行标签或动态策略。

~~~bash
.venv/bin/python -m glm_lab.cache --image-id "$IMAGE_ID" --role p \
  --model /model --draft /draft --runtime runtime.json --root /var/cache/glm-lab
~~~

输出目录下 cache、tilelang、triton、inductor 分别挂载到镜像实际的缓存目录（例如 /root/.cache、/root/.tilelang，以及显式指定的 TRITON_CACHE_DIR、TORCHINDUCTOR_CACHE_DIR）。镜像 ID、GPU 和驱动、主草稿配置或固定配置变动时自动换目录。保留库自身校验，不跨 ABI 硬拷贝。这个工具管理磁盘缓存，不能恢复跨进程 CUDA Graph。GPU 算子、通信、启动预算及结构修改仍走正常重启。

## 测试

~~~bash
.venv/bin/python -m unittest -v test_lab test_resident  # 后者需 pyzmq
~~~

实机范围及计时见 [验证记录](QA.md)。
