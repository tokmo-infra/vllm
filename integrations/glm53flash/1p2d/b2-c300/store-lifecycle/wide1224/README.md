# GLM 5.3 Flash wide1224 源码与离线核验

基准为实际运行过的 glm53-lab:wide1224（sha256:d7bcbf843fe5e664f70105ecc42f9f48e9c6de83274fecd6fe08a4cc5c0bcfef）。用 docker cp 从停止的 P0、P1、D 分别读取安装目录，对照 Git 生成的包和角色覆盖；另用未启动的容器校验覆盖前的包。排除 Python 字节码，原生文件另计。仅对照包无法验证角色：P 保留原 gpu_worker.py、P 调度器和 Store worker，D 使用带静态草稿权重保护的公共 gpu_worker.py 以及 D 的图和投影覆盖。

|内容|文件数|覆盖项|逐文件差异|清单 SHA-256|
|---|---:|---:|---:|---|
|公共包|6631|0|0|24102948d16eefa5ace217a3b6da0e72e1ab6f5c38c11b8cbcd5920fdaae47a2|
|P0、P1 各自|6636|9|0|6d8f474b80a31e6ff4c386e5c62c61c8d6b586ba84057c5b00ee23acb6a8a5a7|
|D|6638|11|0|bdb9f517db17370f4fb2a6100da77053fd72f61f6db7abfa86dc2604d7bc5205|
|CUDA 源及头文件|11|—|0|790990b13f6ea0b0c83ac79d21d078d96164ddc1fb30e6d343159acffe1d4df2|

清单按相对路径升序，每行用小写 SHA-256、两个空格、路径和 LF 拼接后再取 SHA-256。包路径相对 dist-packages，包含角色覆盖的 FlashInfer 文件；CUDA 路径以 opt/ 开头，含上级 local_sm120.cu。另核对 14 个基础原生文件及 4 个 Mooncake 库路径。原生构建上下文 release/lock.json 与三个容器相同：5f646b68f677aa392c055d61c37aaa196292ccd00fcc6c0aa434abfc0a67b673。保留原始源文件空白，重排代码会改变锁。

## 复现

在仓库根目录执行。使用既有的 [基础镜像和三份已校验的外部 ELF](../README.md)，无需中间实验镜像。准备脚本校验包、覆盖、CUDA 和原生输入。构建参数设为 1 才会编译并检查 local、replica、linear、packet、wide 五个库的导出符号。

    p=integrations/glm53flash/1p2d/b2-c300
    w=$p/store-lifecycle/wide1224
    ctx=$(mktemp -d)/context
    python -B "$p/image-source/prepare.py" "$ctx" --lifecycle-native "$VERIFIED_WORKER_ELFS"
    sha256sum "$ctx/release/lock.json"
    test "$(docker image inspect -f '{{.Id}}' local/glm53flash-k5:c300-legacybf1205a)" = sha256:073b4fbde0374f51926a74d21a6060f99727934cb52212fa7aa32b75eabe9c7a
    docker build --network=none --pull=false --build-arg GLM53_BUILD_LOCAL_MOE=1 -t glm53:wide-rebuild "$ctx"
    for r in p d; do
      docker run --rm --network none -e GLM53_C300_ROLE=$r glm53:wide-rebuild --verify-only || exit 1
    done

CPU 检查需要 NumPy 和 clang++。合包检查在宿主端模拟线程索引和布局，不验证 GPU 数值。

    python -B "$w/../test_av_policy.py"
    python -B "$w/../test_verify_budget.py"
    python -B "$w/check_dispatch.py"
    python -B "$w/check_moe.py"

以下为独占 SM120 测试环境的可选数值复验，脚本目录只读挂载，不依赖业务数据。八卡对照测试初始模式为 off，在测试内部切换参考路径与 packet_plan。

    docker run --rm --network none --gpus all -v "$PWD/$w:/checks:ro" --entrypoint python3 glm53:wide-rebuild -B /checks/check_b12_gpu.py --verify-only --controls
    docker run --rm --network none --gpus all --shm-size=8g -v "$PWD/$w:/checks:ro" -e GLM53_C300_ROLE=d -e GLM_LOCAL_MOE=1 -e GLM_EP8_REPLICAS=1 -e GLM_MOE_WIDE_ROWS=100,104,108,112 --entrypoint torchrun glm53:wide-rebuild --standalone --nproc-per-node=8 /checks/check_moe_gpu.py

## 实跑选择

P 不开宽行增量。D 在 GLM_D8=1、GLM_TRIM_DRAFT=1 下释放未共享的静态草稿投影权重，更新需要重启。GLM_AV2=1、GLM_AV2_SKIP_STALE=1、GLM_DL_MIX=1，GLM_LAB_POLICY 指向内容为 30 30 8 的策略文件：30–32 条请求目标 112 行，混批受可用草稿约束。模式 3 可恢复原分档。

D 使用 GLM_LOCAL_MOE=1、GLM_EP8_REPLICAS=1、GLM_MOELAB=packet_plan、GLM_MOE_WIDE_ROWS=100,104,108,112，八卡等行时启用；80/96 沿用原路径。GLM_LOW4_B12=both、GLM_WIDE_B12=1，GLM_WIDE_B12_EXTRA 为逗号分隔的 M:N:K，取上述四个 M、N=4096 和 K=4096/2048/12288 共 12 项，BF16 输出；24576 不加入。改开关需整组重启并重新捕图。
