# 两套 Mooncake 原生源码

不要将 worker 的 ABI3、Engine 与服务端的 CPython 模块混用。两边分别从下表提交应用本目录补丁；同一组 key 的批量 RPC 字段顺序、可选字段及磁盘桶代际须匹配。只恢复 Python 代码而不更新服务端，不能得到该修复。

| 角色 | 基线提交 | 补丁 | 应用后 Git tree |
| --- | --- | --- | --- |
| vLLM worker（P、D） | abf78cd678cc851c1458399da094345d7f764140 | worker.patch | 22676345ca38d70b160610b09e264027340e3652 |
| Master、独立存储 owner | 719735896c86b56fabec6cf3e825fb2ea640597a | master-owner.patch | 99a0ae31345313bf2b34a52f9ab5491a99b26521 |

在对应基线的干净 checkout：先 git apply --check，再 git apply --index；用 git write-tree 核对上表，并在源码根目录对相应的 *.changed.sha256 运行 sha256sum -c。build-worker.sh / build-master-owner.sh 是原始离线构建命令，须用 bash；/work/src 为已锁源码，/work/sysdeps 和 /work/tool 是构建环境提供的依赖，不从运行中的服务取文件。不发布模型、私有构建缓存、密钥或 CUDA 基础镜像。不要用未验证的构建产物替代 native-lock.json / master-owner-elf.json 中的 ELF。
