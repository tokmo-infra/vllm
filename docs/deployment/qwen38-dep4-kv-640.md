# Qwen3.8 Flash：单机 DEP4 细页复用与 GDN 状态打包

实测为单机 TP1/DP4/EP4，主模型权重及 KV 为 NVFP4，DFlash2 草稿保留原权重、使用 FP8 E4M3 KV。此验收覆盖本机耦合与 GPU 前缀缓存。

| 配置 | 实测值 |
| --- | --- |
| 物理页、匹配粒度 | `--block-size 640 --prefix-match-unit 640` |
| 恢复点间隔 | `--prefix-cache-retention-interval 12800` |
| GDN 双层打包 | `VLLM_EXPERIMENTAL_KV_ANCHOR_PACK=1`（默认关闭） |
| DP / 每 DP 序列 / batch | 4 / 32 / 3200 |
| DFlash / Decode Graph | K=5，FULL_DECODE_ONLY，6、12、…、192 |
| 上下文 / 显存利用率 / Engram | 1,048,576 / 0.95 / GPU |

用保留的 CAP48 ABI3 镜像（内容 ID `sha256:41170cedc88e6e20d703d610d707b52764bce956611ca0a139c21746639c7948`）复跑时，将本分支的 `vllm/v1/core/kv_cache_planning.py` 只读挂载到容器中的同名已安装模块。原文件 SHA256 为 `520e58229a7255b3bcb69d429e6a40a06dc08af8d4d1db3820b65bdc87b27c`，实测文件为 `785887bb40e22970304f63f508dfc025475d9237fdb84cc172aa96f9ea207d06`。启动后逐 DP 检查 `Recurrent pair packing` 日志；实测 40→22 组。布局在初始化时评估，保留 GDN 状态原精度。

9 对同 token IDs 的真实 SWE 续轮，平均输入 148,063 tokens。原 3200 页到最终 640 打包版：加权命中率 96.535%→97.640%，平均实算 5,130→3,494 tokens，平均 TTFT 634→456 ms。同卡冷 prefill 为 11,419 与 11,418 tok/s。隔离打包收益时，同为 640 页、同 8 条请求同时驻留，两轮采样的活跃 KV 峰值均为 66.49%→50.28%；该比例代表活跃块，并非显存预留量。长提示并发分叉及反向读回验收通过。打包的稳定收益是降低活跃 KV 占用，首字改善按细页方案整体统计。
