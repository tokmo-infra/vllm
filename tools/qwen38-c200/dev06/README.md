# DFlash dev06 短页：统一 P/D 镜像底座

本目录移植实测 dev06 的 **stock** 运行源码。它是 CAP48 的底座，不含 CAP48 本体、
CAP24、新 P 实验、编译缓存、权重或宿主机地址配置。不是新的 GPU 验收结果。

## 源码对照

[source-map.tsv](source-map.tsv) 以容器内的模块路径为键，覆盖基镜像 54 个 P / 49 个
D 清单条目以及 dev06 的 P32/D33 活动挂载，共 76 个路径。各列分别记录：当前移植
分支的 Git 父本 bd75 的源码 SHA、实际基镜像 D/P 的 SHA、冻结 dev06 两角色的最终
来源/预期 SHA/本仓库安装源。来源相对于原实验根；

tools/qwen38-c200/dev06/prefill/ 下是必须隔离的 14 个 P 文件；D 及共享版本写入
标准 vllm/ 源码，不通过模块内的环境分支切换代码。源列的 `-` 表示不安装：若
有 SHA 则继续继承镜像，若无 SHA 则该角色无此文件。注意 bd75 的 Git 树**不是**
镜像的 Python 树；基镜像来自 nightly e0d00e4b8eb0c89ec30921d0695cfdd409e9c211
加历史角色补丁。

- 83 上实际镜像 ID 为 5c375ad856c2ce455752dc506aa9b80aeec527979eb750540cb5fd559300d5ac。
  仅读 overlay 层核对两个模块根的 76 × 2 路径（含不存在项），与清单及继承项完全一致。
  round4 归档、dev06 目录、round5 arm-ref、round6 发行 staging 中 P32/D33 的源码
  都与冻结角色回执的 SHA 清单一致。
- P 的 qwen3_dflash.py 继承该 nightly 原版；D 从 dev06 mount 取版本。生成镜像时
  必须把 P 原版显式写入 P 根，不可让 D 的文件顺硬链接改写 P。scheduler、runner、
  connector、Store 和 GPU runner 辅助文件的其它角色差异同样按 SHA 保留。
- qwen4_exp 的 NVIDIA qsa.py 同时导入 common/qsa_indexer.py 与
  nvidia/qsa_indexer.py，两者都保留。kv_cache_planning 负责短页配额，KV manager
  和 GPU runner 分别进入 a019_short_pages 的 scheduler/worker 路径，Mooncake
  connector 及 Store 分别使用 exact wire 与短页 Store 绑定。draft_suffix.py 是
  Store worker 的实际依赖，不是同名旧实现备份。
- 不入镜像：dev04 和 diag05 的源码副本、validation/ 与验证补丁、旧实验 launcher、
  live-src/ 和 dflash-prep/runtime-*快照。/opt/qwen38-patch/vllm 是旧构建的
  staging 副本，不是服务的模块根；不会拿它覆盖 dev06。基镜像层未找到相关
  *.bak*、*.orig*、*.save* 或*~ 名称；构建清除两个活动根的旧 .pyc。
  旧 P 的 ttft_flight.py 与调用者已在基镜像和冻结服务源中实际启用，按原样保留；
  本移植不新增或启动 P 诊断。

## 构建与整合

从仓库根用已有 uv 环境（指定其解释器），在 Linux/amd64 使用已导入的精确
bd75 镜像 ID 构建。脚本不运行服务、不开 GPU，也不重编 nightly 的扩展。

~~~bash
uv run --no-project --python "$UV_PY" -- python -B tools/qwen38-c200/dev06/stage.py
uv run --no-project --python "$UV_PY" -- python -B tools/qwen38-c200/dev06/stage.py \
  --stage "$NEW_CONTEXT"
bash tools/qwen38-c200/dev06/build.sh "$NEW_CONTEXT" qwen38:dev06-base
~~~

输出 target 为 `dev06-base`。完整配置与 runtime 文件不需要源码 bind mount；构建中
会验签两个角色清单。入口沿用基镜像的 qwen38-serve，依
VLLM_QWEN38_PD_ROLE=prefill/decode 选中原活动根。CAP48 可在此 target 上增加 D 专用
文件与独立的最终清单，不要修改已冻结的 dev06 SHA 来冒充基线。

两角色同时启用 QWEN38_DRAFT_SHORT_STORE=1、QWEN38_DRAFT_SWA_SPLIT=1、
QWEN38_DRAFT_SWA_EXACT_WIRE=1 和 VLLM_USE_V2_MODEL_RUNNER=1，保留冻结配置的
QWEN38_GDN_ROW_PACK=0。目标 KV NVFP4；DFlash 草稿 FP8 E4M3、TRITON_ATTN、
configured K=5（D 最多验证 6 token，P 只建上下文），block-size 与 prefix-match-unit
均为 3200。短页只用于草稿，物理 tile 为 128 token，Store 检查点保留 2047 token
有效历史。实际 RDMA、Store namespace、模型及图配置沿用冻结配对，由整合者提供。

本提交只做源码、静态构建上下文与 CPU 检查；镜像构建、GPU 及服务级对照仍需验收。

这是实测字节移植，不是直接安装此 worktree 的 vLLM。原文件的格式、SPDX、
若干静态类型及旧 API 调用保持不改，相应的上游钩子不作为本次本地移植门槛。
