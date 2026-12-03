# Qwen3.8 CAP48 native decode image layer

This is the second source layer, after the dev06 DFlash2 base (6484b6c70).
It packages the ABI3 CAP48 P2P kernel and the merged DEP / verification-width
D role overlay without changing the stock D or P role roots. Build inputs must
be staged together; this is not an ABI2 binary drop-in.

## Build and package inventory

Build from the repository root using the **same** prepared dev06 image as the
base for all three roles. DEV06_IMAGE must contain the first patch's effective
D tree (not the bare bd75 nightly D tree) plus the existing P and entrypoint.
DEV06_D_VLLM can point to an alternate baked dev06 D tree in that image; on a
merged base, its default is the 3.12 system package. The build verifies all 33
measured dev06 D file hashes and the five stock layout source hashes. A missing
or different dev06 tree is an error, not a reason to remove these checks.

    docker build --platform linux/amd64 --network none \
      -f tools/qwen38-c200/native-cap48/Dockerfile \
      --build-arg DEV06_IMAGE="$DEV06_IMAGE" \
      --build-arg CAP48_BUILD_IMAGE="$CAP48_BUILD_IMAGE" \
      -t "$UNIFIED_IMAGE" .

Supply locally available content-pinned images. CAP48_BUILD_IMAGE requires
CPython 3.12, PyTorch 2.14.0+cu130 (identical C++ ABI to runtime), CUDA 13.0.88
with nvcc/cuobjdump, compatible C++ toolchain, Ninja and uv. Build runs without
NVIDIA devices, network, or downloads. It imports the SM120a NVFP4 extension,
checks ABI3, CAP48 P2P geometry and workspace for DEP2/4/8/16, and checks four
kernel templates. These are build checks, not runtime qualification.

The versioned kernel/ and overlay/ directories and manifests contain the build inputs.
To reproduce the builder, copy builder/Dockerfile, builder/verify.sh and the matching
NVIDIA CUDA 13.0.85 nvdisasm executable into an empty directory. Build that directory
with docker build --network none using the tag chosen for CAP48_BUILD_IMAGE. The
build-stage preflight checks the executable digest and toolchain.

The three outputs are native.so, sm120_fp4.py and artifact-pins.json. The JSON
records variant sharedprecision-dep-v1-p2p, geometry_abi 3 and the actual SO
and wrapper SHA-256. All three are baked together; assembly compares both
hashes, including the wrapper's source pin, and CAP48 entrypoint and workers
recheck the baked pair. Do not override them via host mounts. Keep the emitted
pins with the image ID when recording results; equal inputs do not guarantee
a byte-identical ELF. Do not commit binaries or the generated pins.

Paths below are relative to tools/qwen38-c200/native-cap48/ on the source side.
The Dockerfile contains the COPY instructions; do not COPY the whole lab.

| Source | Image target / purpose |
| --- | --- |
| kernel/{sm120_fp4.py,sm120_fp4_mega_moe.cu,sm120_nvfp4_geometry.h,stock_layout.h} | /opt/cap48-src/kernel/ in builder only |
| build.sh, build_native.py, native.sha256 | /opt/cap48-src/ in builder only |
| Builder /opt/cap48-out/{native.so,sm120_fp4.py,artifact-pins.json} | /r6-sharedprecision/ in final image, image-owned/read-only at runtime |
| overlay/model_executor/layers/fused_moe/runner/moe_runner.py | /opt/qwen38-cap48/vllm/model_executor/layers/fused_moe/runner/moe_runner.py |
| overlay/model_executor/layers/quantization/modelopt.py | /opt/qwen38-cap48/vllm/model_executor/layers/quantization/modelopt.py |
| overlay/models/qwen4_exp/nvidia/model.py | /opt/qwen38-cap48/vllm/models/qwen4_exp/nvidia/model.py |
| overlay/v1/worker/gpu/{cudagraph_utils,dp_utils,model_runner}.py | /opt/qwen38-cap48/vllm/v1/worker/gpu/ |
| r6_sharedprecision package (six modules) | /opt/qwen38-cap48/vllm/r6_sharedprecision/ |
| cap48.paths, dev06.sha256, stock-fallback.sha256, native.sha256, materialize.sh | /opt/qwen38-cap48-build/ (assembly only); copies the verified dev06 D tree to the isolated role root then replaces only cap48.paths |
| build_native.py (stdlib verify mode) | /usr/local/libexec/qwen38-cap48/build_native.py |
| entrypoint.sh | /usr/local/bin/qwen38-cap48-serve, delegates to the existing /usr/local/bin/qwen38-serve |
| licenses/ | /usr/share/licenses/qwen38-native-cap48/ |

## Role and mounts

Use identical image IDs for P, dev06 D and CAP48 D. Default
QWEN38_D_VARIANT=dev06 leaves the original role entrypoint/path unchanged;
no R6_NATIVE_MODE or native control mount on P or dev06 D. For CAP48 D set:

    QWEN38_D_VARIANT=cap48
    VLLM_QWEN38_PD_ROLE=decode
    R6_NATIVE_MODE=perf
    R6_NATIVE_RUN=<fresh-unique-label>
    R6_NATIVE_LAYERS=all
    R6_NATIVE_BUCKETS=auto
    R6_SHAREDPRECISION_MIN_KV_BLOCKS=1600
    R6_SHAREDPRECISION_MIN_FREE_MIB=1024

Historical reference configuration: D TP=PP=1,
DP8=EP8, linear experts, allgather/reducescatter fallback, V2 runner,
FULL_DECODE_ONLY, DFlash K5 (target width 6), cap 32 sequences / 1024 batch
tokens, .96 GPU utilization and main KV/prefix units 3200. P is unchanged:
two DP4 groups on a separate P node, with the existing cache/wire settings.
For the measured shape set R6_NATIVE_BUCKETS=24 explicitly. The default auto
passes selection to the merged width policy, which chooses eligible FULL
verify shapes for the actual configured width and CAP48 workspace. Do not
report auto as an N24-only or previously measured run. Only main MoEs are
selected; draft/shared experts and stock fallback stay unchanged.
Do not pass prefill PYTHONPATH or bind-mount old per-file D overrides into
CAP48; that would bypass the role root. The
[4P+8D short-store/L3 profile](../../../docs/deployment/qwen38-4p8d-c170.md)
mounts its separately verified Store worker into the CAP48 role root. For MTP3
the verify width is 4. See the deployment guide for other K.

- CAP48 requires a compatible local SM120 DEP group. ABI3 checks rank/device
  identity, local host and CUDA peer capabilities and validates actual IPC
  peer access at startup. No ep8-timing.json or machine identifiers are copied
  or mounted. Only DEP8 corresponds to the historical measurement; other
  supported geometries require separate correctness and throughput evidence.
- Mount a unique empty operator-owned 0700 directory read/write at
  /r6-sharedprecision-control; make it available to the service UID. It
  receives rank-0.sock through rank-(DEP size minus one).sock. No TCP listener. Each accepts
  one line: snapshot followed by newline. Read only when the exclusive load
  generator is stopped and D running/waiting gauges and generation/draft
  counters are stable. Compare all ranks’ before/after receipts for the same
  worker/rank/run, zero native errors and equal epoch deltas; divide calls
  per rank by enabled layers. Never add socket reads to timed requests.
- Preserve ordinary dev06 mounts: operator-owned model and draft at
  /model and /draft (read-only), model/tokenizer config overlays, and
  /pd/mooncake.json as a read-only configured input. Preserve the private
  /candidate-jit FlashInfer cache and the separate vLLM, TorchInductor and
  Triton writable cache paths; supply the existing pinned stock fallback
  independently. The runtime checks the loaded fused_moe_120.so SHA and
  checkpoint index. RDMA devices, host networking/IPC policy, Store, Router,
  and candidate-specific fresh namespace remain operator responsibilities.
  No model, draft, JIT blob, wheel, endpoint config, host path or credential
  belongs in this patch. Only the control directory is a CAP48-specific bind.

Historical ABI2 reference (not an ABI3 result): hard800 3384.63 vs 2734.23 output tok/s (+23.79%) on
one all-layer CAP48 diagnostic; both arms produced identical token counts
and 64 truncations. The separate functional phase was 32/32; the timed
window had 480 native EP8 steps, not an all-shape coverage proof. The run's
controller retained a teardown rc=2 and lost one KV page per rank vs stock.
1600 is a diagnostic gate, not proof of zero capacity loss. This source
layer, source-built ELF and live topology gate need a fresh unified-image
A/B before attributing any gain to the new image.
