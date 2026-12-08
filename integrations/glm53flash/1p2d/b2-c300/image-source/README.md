# C300 镜像源码对齐

以 82 上原 C300 legacybf1205a 的 vLLM 镜像 sha256:073b4fbde0374f51926a74d21a6060f99727934cb52212fa7aa32b75eabe9c7a 实际安装目录为准。Git 根目录 vllm/ 同步该包的 6,629 个非编译文件，不用某个历史 Git SHA 猜镜像内容；原角色差异继续由上级 overlays/ 精确记录。基镜像标记为引擎 c1ba6ab3e、vLLM 构建 16463f0f3。upstream-image-package.sha256 是叠加修复前的清单。

没有把 .so、Rust 可执行文件、.pyc 或第三方二进制放进 Git。运行制品继续复用锁定的基础镜像和原生二进制；本次仅对齐安装包及生效层，不承诺从当前仓库重编同一个原生 wheel。
