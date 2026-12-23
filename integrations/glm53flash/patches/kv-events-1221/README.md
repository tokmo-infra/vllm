# GLM 5.3 Flash · KV Events 1221 Master

这组补丁对应使用 KV Events 的 CUDA 版 Master，保留 offload、分层事件和原 SDK。不是通用 CPU 构建的 71973589 源码；不要叠加旧版 FIT。构建前校验原始 master_service.cpp，按以下顺序在未修改的 1221 源码上应用：

在当前目录为本文件所在目录的 shell 中运行，MC_SRC 指向独立的 1221 源码副本：

~~~bash
set -eu
patchdir=$PWD
cd "${MC_SRC:?}"
echo '9a13ff8b04ae008ac10c5f7d24b85988ea5f2c7661c140c4a74c19f4a53faa8e  mooncake-store/src/master_service.cpp' | sha256sum -c -
git apply "$patchdir/../mooncake-occupied-accounting.patch"
git apply "$patchdir/mooncake-fit-v2.patch"
~~~

沿用源版本工具链，开启 ENABLE_KV_EVENTS、USE_CUDA，构建 mooncake_master。此次实装 SHA-256 为 bd44adb5e531993ec6ebb0410150ffc707028f5d845a08075b6e4007bbba1d64。Master 参数：高水位 0.95，淘汰比例 0.10；MC_EVICTION_FIT_REQUEST_BYTES=31457280、MC_EVICTION_FIT_MIN_SLOTS=256、MC_EVICTION_FIT_CHECK_MS=1000。确认日志出现 EVICT-FIT，两个段各最多计 256 个可容纳槽位，不能把 512 当成总容量。水位用实际占用，监控仍展示载荷字节。净释放不超过容量 0.1% 时退避 32 至 512 ms，其他清理任务继续运行。

隔离小池使用独立无外网的网络空间，只有回环和 dummy qa0（192.0.2.87/32，允许系统默认 tunl0）。Master 只监听 127.0.0.1，端口 63341/63342/63343，水位 95%，淘汰 5%，FIT 30 MiB、2 槽、1 秒。客户端同网络空间，使用配套 SDK 和 P 覆盖层 worker.py。逐项空池运行 python pressure_probe.py mixed /path/to/worker.py，可替换为 stress、frag、pin、sim。mixed 双内存段 160 笔五种块，首次写失败 8 → 0；pin 锁定 31 个对象，保持 2.8 秒，采样窗口扫描触发 368 → 11。sim 在约 413 ms 后提供容量，用于单独检查受限补写。不能据此推断完整 C200 的命中率。
