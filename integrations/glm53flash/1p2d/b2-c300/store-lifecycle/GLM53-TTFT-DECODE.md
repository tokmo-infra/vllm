# GLM‑5.3 Flash：长对话首字与 Coding Decode

2026-12-22。vLLM 319b46e4 的包清单、生命周期锁和角色覆盖合成后，与生产两组 P（各 6,634 个文件）及 D（6,636 个文件）逐项相符。Router 从 2716113 继续，保留 Shim UNC 预算与预留。生产挂载的 Router 标记和接口符合基线，但不同工具链重编未复现相同二进制摘要。

## 构建与回退

沿用[生命周期构建说明](README.md)，以 runtime-lock.json 的 BASE 和 native-lock.json 的三份 ELF 运行 image-source/prepare.py --lifecycle-native。不要使用叠加旧实验的镜像作 BASE。需要本地专家时给 docker build 添加 --build-arg GLM53_BUILD_LOCAL_MOE=1，需要支持 sm_120a 的 nvcc；默认不编译。P/D 共用镜像，分别用 GLM53_C300_ROLE=p 和 d 跑 --verify-only 后启动。保留旧镜像作整体回滚。

- 分词：保留原缓存域。布尔 thinking 不再绕开分段复用，其他类型回原路径；跨轮保持相同 reasoning_effort，模板变化仍会影响 KV。
- Mooncake：按实际请求末尾确定 DFlash 窗口，中间检查点独立处理。140,032 token 案例从误判 0 恢复至 139,776，删任一必需页仍拒绝该命中。无需清缓存或改 Master。
- D 仅在双接收端、直传身份完整且备选 Store 不查不写时启用分组前缀复用。线上 Store 开查询时保持共同前缀。不要为复现而关闭线上 Store；此功能不代表生成 KV 自动回传 P。
- [Router 配置和回退](https://github.com/tokmo-infra/router/blob/1371d2bef04630d28ebfc43bdcbbd86cd30805b6/DEPLOYMENT.md)：实验 P/D 都用 cache_aware，VLLM_ROUTER_LONG_PREFIX_AFFINITY=1。默认关闭，原 D 轮询可保留，Shim 指定 P 时优先遵守。

## P 端固定使用 short

P 角色直接使用内置调度器，无需策略参数、策略文件或单独调度器类。升级时移除旧的策略文件环境变量、目录挂载与自定义调度器参数。每卡启动参数：

~~~sh
--max-num-batched-tokens 1536 --long-prefill-token-threshold 512 --long-prefill-token-threshold-adaptive
~~~

按剩余工作量稳定排序队头至多 8 条普通请求；累计被超过至少 4 次后不再参与下轮重排。缓存提示只影响排序，不代替 KV 校验。保留长请求基础预算和余量回填。预算 1536、基础 512 时，块对齐前，两条长请求各 768；256 与一条长请求可分 256 和 1280；三条长请求各 512。异步 KV 等待、优先级队列等不安全场景保留原约束。Router 的调度策略独立。

本次统一 P/D 镜像 ID：a7d6bdee87567b694ad0fb4c29a707f61260ae405054049807ffe3570606d0de。按 source-lock.json 和角色文件逐项核对，P 6634、D 6636。P 端缓存写入只对分配失败的键做限次补写；读重试要求两种原生保护均生效且逐键字节数完全一致。配套 [KV Events 版 Master 修复](../../../patches/kv-events-1221/README.md)。

## 可选 D 端 M4

仅在已验证的 SM120 单机 TP1/EP8、DFlash2 K5、主 KV NVFP4、草稿 KV FP8、KDA BF16、单执行流启用。不开 DBO，32 seq、1024 batch、Graph 上限 192。投机配置保留原模型并启用 enable_adaptive_verification。以下仅传 D，移除对应变量并重启即可回退。

~~~sh
GLM_AV2=1
GLM_AV2_SKIP_STALE=1
GLM_SMOOTH=1
GLM_TRUST3=1
GLM_KDA_FAST=verify
GLM_D8=1
GLM_LOCAL_MOE=1
GLM_LOW4_B12=both
~~~

- 按 DP 负载动态分配验证预算，不识别语言。小批通常验 5，大批平均验 3，图回填受 logits、草稿数和图容量约束。可选 GLM53_VERIFY_POLICY_DIR 指向只读目录，每 500 ms 至多读一次 glm2width（20–45，十分之一枚）和 glm2gain（0–100，千分之一），默认都为 30。
- GLM_D8 仅用于草稿 MLP 和候选投影；不改目标权重。GLM_LOCAL_MOE 保留原通信，不支持的布局或未编译时回退。GLM_LOW4_B12 仅对 4 组投影的 6/12/18/24/48 行启用 B12x。单机 D 实验 NCCL_MIN_NCHANNELS=8、NCCL_IB_DISABLE=1，不能套用到跨机 NCCL；Mooncake RDMA 独立配置。

## 隔离实验依据与验证

以下来自 84/88 历史实验，非本次合并后重跑的线上成绩；未覆盖生产 UNC 分配。TTFT 包含路由、P 排队、预填、传输及首步。不同阶段收益不能相加。

| 场景 | 实验基线 → 候选 | 口径 |
|---|---:|---|
| 热多轮 C16 / C32 | 4.576 → 2.719 s / 5.250 → 4.004 s | 约 14 万前缀，每轮增加 1–3k，自然生成最多 1024，每版 32 / 96 条 |
| 双方均热同工单 | −31.96% / −20.90% | 31 / 95 对，均至少命中 13 万 |
| Coding C160 / C192 | 5744.57 → 6350.69 / 6323.89 → 7188.80 tok/s | 不重复 SWE，温度 0.1，high，强制 2048，M4 两批均值，基线为上一轮自适应 |
| Coding C32 | 1958.29 → 1921.77 tok/s | 该组 −1.87%，上线时应监控低并发和尾部 |

仓库根目录运行 integrations/glm53flash/hf_chat_segment_qa.py（传 tokenizer 目录）、本目录 test_dflash_tail.py、test_prefill_policy.py、test_av_policy.py、test_verify_budget.py。test_store_lifecycle.py 分别传通用及 P 覆盖的 mooncake_store/worker.py。SM120 使用 check_acceptance_gpu.py、check_fair_gpu.py、check_kda_gpu.py --check-only、check_low4_gpu.py 验证算子。上线前另跑真实 Shim/Router 多轮、Store 命中与排队、不同并发 Decode 对照。
