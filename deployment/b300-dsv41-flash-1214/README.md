# Flash 1214 on B300

Build one engine image for both prefill and decode. Use the local CUDA 13.5
base image pinned by ID in the Dockerfile. It already contains the native
extensions and vLLM at the base revision in `build.py`. The production delta
consists of eight Python files, including the decode-only first-token guard.
Run from a checkout containing both pinned commits.

```bash
set -euo pipefail
recipe=deployment/b300-dsv41-flash-1214
out=$(mktemp -d)
.venv/bin/python "$recipe/build.py" . "$out/context"
cmp "$recipe/files.sha256" "$out/context/files.sha256"
DOCKER_BUILDKIT=0 docker build --pull=false --network none \
  --iidfile "$out/unified.id" "$out/context"
```

Distribute the built artifact once and compare the Docker image configuration
ID on all hosts. The deployed ID is
`sha256:83376b5da48ab19763c4532c8df970fb6ce2a04204311abcc9f0aa7023d8367e`.
A separate build can produce a different ID. Before either role starts, run
`sha256sum -c /opt/flash1214/files.sha256` from the Python site-packages
directory. Leave the image's Python files unmodified at runtime.

For each of the four DP2 prefill groups, enable
`--no-async-scheduling --disable-nccl-for-dp-synchronization`.
Keep the existing prefix cache and Mooncake configuration. Decode uses DP8.
Keep DSpark at five speculative tokens with adaptive verification disabled.
The Dynamo KV router uses a decode active request weight of 1024.

Validate both gRPC services and all eight prefill ranks. Test streaming and
ordinary completions with thinking enabled and disabled. See the
[first-token guard](../../docs/features/flash1214_first_token.md).

## Adaptive prefill

For each of the four DP2 prefill groups, use the scheduler shipped in the
image. Remove the scheduler class override and both scheduler file mounts.
Pass the [prefill arguments](prefill.args) once after the explicit `--`
separator in `vllm-rs serve`.

```text
--max-num-batched-tokens 16384
--long-prefill-token-threshold 1024
--long-prefill-token-threshold-adaptive
```

One eligible request can use the batch budget. For N > 1, the per-request
chunk cap is `max(1024, 16384 // N)`, subject to the remaining step budget
and block alignment. Keep KV events, Mooncake Store, and Dynamo admission
for L/XL requests enabled. Leave the decoder arguments unchanged.

Drain two prefill groups together. Refresh the Conductor subscriptions
and Shim rank discovery when the worker set changes. Confirm four groups,
eight connected event sources, and a cache hit before the next pair.

## Managed Python model identity

Supply `--served-model-name deepseek-v4.1-flash-1214` to the decoder twice,
once **before** the explicit `--` separator for the Rust frontend and once
**after** it for the managed Python engine. Otherwise Python can identify the
model as `/model` and skip the first-token guard. The public model listing
alone cannot detect this. Verify the Python engine initialization log and
test a seeded short completion with reasoning enabled.

Run `.venv/bin/python deployment/b300-dsv41-flash-1214/check_deployment.py plan.json`
against the host plan before launching.
