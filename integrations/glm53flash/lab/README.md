# GLM-5.3-Flash 调度实验室

以 C300 余量回填的 P overlay 为准。实验栈加载一次模型，在请求波次之间切换单请求阈值、均分和双请求回填策略。默认部署不导入本目录。调参不重启 GPU Worker，也不重建 CUDA Graph、Mooncake 或 D。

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
.venv/bin/python -m unittest -v test_lab
~~~

实机范围及计时见 [验证记录](QA.md)。
