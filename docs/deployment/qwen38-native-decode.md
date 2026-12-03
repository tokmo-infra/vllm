# Qwen3.8 Flash NVFP4：短页与 Decode MoE 部署

两实例 DEP2（共 4 卡 P）与单实例 DEP8（8 卡 D）的保留部署，见
[4P+8D DFlash2 / L3 复现](qwen38-4p8d-c170.md)。

同一镜像提供 P、原版 D 和优化 D 三条路径。主模型 KV 使用 NVFP4。DFlash2 的 FP8 草稿使用短滑窗页；MTP3 使用内置草稿头。切换草稿方法时，给 P、D 设置新的共享 Store 命名空间。

## 构建和启动

先按 [dev06 构建说明](../../tools/qwen38-c200/dev06/README.md) 准备角色底座，再按 [CAP48 构建说明](../../tools/qwen38-c200/native-cap48/README.md) 编译扩展和运行镜像。在每个节点执行 `docker image inspect -f '{{.Id}}' "$IMAGE"`，确认内容 ID 完全相同。模型、YaRN 配置、Mooncake Store 和 Router 的准备见 [部署手册](../../tools/qwen38-c200/README.md)。

示例为一台 P 主机上的两个四卡实例和一台 D 主机上的一个八卡实例。设置主机环境变量：`IMAGE`、`HOST_IP`、`MODEL`、`YARN_CONFIG`、`TOKENIZER_CONFIG`、`MOONCAKE_JSON`、`RUN_DIR` 和本轮唯一的 `CACHE_PREFIX`。P 另设两个实例共用的 `TOKENIZER_SHARED`（含本轮 epoch 文件）。两边使用相同的 `METHOD`、`K` 并在 DFlash 模式设置 `DRAFT`。命令从仓库根运行：

~~~bash
launch=tools/qwen38-c200/native-cap48/launch-instance.sh
# P 主机
GPUS=0,1,2,3 INSTANCE=p0 PORT=18410 BOOTSTRAP_PORT=19710 RPC_PORT=19711 bash "$launch" prefill
GPUS=4,5,6,7 INSTANCE=p1 PORT=18111 BOOTSTRAP_PORT=19310 RPC_PORT=19600 bash "$launch" prefill
# D 主机。独立的运行目录用于每次实例启动。
GPUS=0,1,2,3,4,5,6,7 INSTANCE=d0 PORT=18210 BOOTSTRAP_PORT=19400 RPC_PORT=19900 bash "$launch" decode
~~~

| 草稿方法 | 逐路 seq | 每次验证宽度 | D 侧 FULL Graph 上限 |
| --- | ---: | ---: | ---: |
| DFlash2，K=5 | 32 | 6 | 192 |
| MTP，K=3 | 32 | 4 | 128 |

Graph 大小按每路 `SEQS × (K+1)` 生成。CAP48 指优化工作区每路能处理的 token 行数，与服务的 Graph 上限和客户端并发是三个不同的数值。全局并发变化后，优化能否命中取决于**该步各 rank 的真实验证形状**。P 保持两 API、batch 2048；D 一 API、batch 1024。

复现历史结果时，D 端将 FLASHINFER_CACHE 指向带实测 CUTLASS JIT 模块的目录；运行时会核对已加载模块的哈希。K5 原版测量取 NATIVE_BUCKETS=24；泛化测试可选择 auto。

## 如何验证收益

用 `NATIVE=0` 运行 stock D，再用相同镜像、相同输入和输出限额启动优化 D。保持相同的主模型、草稿、Graph 范围和缓存初态。检查原版及优化版的 FULL Graph 捕获完成，统计各 rank 在计时区间的 native 调用增量并核对输出质量。

历史 DFlash K5/EP8、C32 配对（原始优化实现）：

| 冻结负载 | stock → native 输出 tok/s | 平均 TPOT | 平均 TTFT |
| --- | ---: | ---: | ---: |
| 64 × 800 | 2734.23 → 3384.63（+23.79%） | 9.42 → 7.16 ms | 701 → 757 ms |
| 64 × 2048 | 2815.50 → 3599.01（+27.83%） | 9.50 → 7.02 ms | 742 → 899 ms |

这些数字描述 DFlash K5 的 D 端吞吐与首字延迟权衡。MTP3 和其他 EP 布局按各自的实测结果判断。
