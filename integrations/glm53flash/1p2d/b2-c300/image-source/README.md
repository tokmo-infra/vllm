# C300 镜像源码对齐

以 82 上原 C300 legacybf1205a 的 vLLM 镜像 sha256:073b4fbde0374f51926a74d21a6060f99727934cb52212fa7aa32b75eabe9c7a 实际安装目录为准。Git 根目录 vllm/ 同步该包的 6,629 个非编译文件，不用某个历史 Git SHA 猜镜像内容；原角色差异继续由上级 overlays/ 精确记录。基镜像标记为引擎 c1ba6ab3e、vLLM 构建 16463f0f3。upstream-image-package.sha256 是叠加修复前的清单。

没有把 .so、Rust 可执行文件、.pyc 或第三方二进制放进 Git。运行制品继续复用锁定的基础镜像和原生二进制；本次仅对齐安装包及生效层，不承诺从当前仓库重编同一个原生 wheel。

## 历史版本（d0a62c19）

- 标签：local/glm53flash-k5:c300-source-storefallback-20261208
- 82 上实测 image ID：sha256:52ede0cd2e857605fc9651daab40564632150db7e511afc8a1e3e054904e0650
- 只叠加 01415d1 对应的 Store scheduler：SHA256 4a407b19617339ba321f547166e579daa5ba5db239fcd706545ef225d607af49。直接 P→D、Router 和 Store 镜像、拓扑、Graph、K5 均不变。OOM 修复不在此发布中。

P/D 使用相同 image ID。按旧模板运行，去掉旧 vLLM/FlashInfer 源码覆盖挂载和对镜像 ENTRYPOINT 的覆盖，保留模型、缓存、凭据、NUMA 和网络设置。设置 GLM53_C300_ROLE=p 或 d，镜像参数后传原有 serve 命令及参数。如旧容器以 NUMA 包装器作 ENTRYPOINT，保留同一 CPU/内存亲和（例如使用原外层包装器，传入镜像中的 python3 -B /opt/glm53-c300/activate.py，再传 serve 和原参数）。启动器在导入 vLLM 前按角色安装锁定覆盖文件，拒绝源码路径上的外部覆盖；请求路径不新增处理。容器根层须允许启动器写入，不应更改已创建容器的角色。

以下命令仅在历史提交 d0a62c19 的 checkout 下运行。此分支的构建与核验见[生命周期修复](../store-lifecycle/README.md)：

    root=integrations/glm53flash/1p2d/b2-c300/image-source
    context=$(mktemp -d)/context
    python3 -B "$root/prepare.py" "$context"
    test "$(docker image inspect -f '{{.Id}}' local/glm53flash-k5:c300-legacybf1205a)" = sha256:073b4fbde0374f51926a74d21a6060f99727934cb52212fa7aa32b75eabe9c7a
    DOCKER_BUILDKIT=0 docker build --network=none --pull=false -t local/glm53flash-k5:c300-source-storefallback-20261208 "$context"
    for r in p d; do
      docker run --rm --network none -e "GLM53_C300_ROLE=$r" local/glm53flash-k5:c300-source-storefallback-20261208 --verify-only
    done

82 上验证：P 6,634 / D 6,636 个生效文件逐字节匹配，按角色执行 CUDA 环境下的 serve --help 均通过；无角色和旧源码 bind 两种反例均拒绝。未启动模型服务、未跑 C300；原 C300 性能数字属于原配置，不是本镜像的新成绩。重建后的镜像 ID 可能不同，同次部署的两个角色使用同一个验收制品。
