# GLM 长历史 Chat：可选的 CPU 分词缓存

这是 vLLM API 进程内的有界缓存，不是 GPU/Mooncake 前缀 KV。默认关闭。仅对固定 GLM tokenizer、支持的 Chat 模板和编码参数、已有非空 cache_salt 启用；不更改 KV 键、消息、图片处理、采样、调度或 RDMA。旧 Router 不需要升级。

仅在单租户或入口已验证缓存隔离域的部署，将 VLLM_GLM53_HF_CHAT_SEGMENT_CACHE=1 与既有非零 tokenizer L1 配置合用。客户端可填写的盐不是身份认证。在未验证隔离的共享入口，不要打开，更不要补公共盐。没有盐的请求不复用。清除开关并重启相应 API 实例可恢复原分词路径；勿单独挂载源码覆盖已锁定的生产镜像。

离线核验：使用已安装的服务依赖和固定 tokenizer 目录，执行 python integrations/glm53flash/hf_chat_segment_qa.py /path/to/tokenizer -v。脚本应作为独立进程运行。hf_chat_cached 计数代表走到候选编码器，不等于每段都命中。

2026-12-09 隔离 87/88：约 20.6 万输入，带盐、8 张合成图片，四组各 13 条热请求；同口径返回 OK。正、反序的 P 阶段配对中位差 -223/-216 ms，D 为 -209/-209 ms；首模型输出配对中位差 -392/-660 ms。不是线上 P99，也不能外推到无盐请求。未改变默认部署配置。
