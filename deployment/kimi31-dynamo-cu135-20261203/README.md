# Kimi K3.1 Dynamo / cu135 experiment

Use the **unmodified official cu135 nightly**, pinned by image ID and manifest
in [image-lock.json](image-lock.json). The runtime source is
`1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84`; no custom image build is required.

This branch preserves the experiment history. The earlier KDA session_latest
cherry-picks are reverted at the user's request. The final vLLM, tests and docs
files match the official base commit; there is no active retention patch,
journal, session TTL, cross-P coordinator or custom image overlay.

The performance experiment launches P92 + D93: 1P1D, 16 B300 GPUs, with
TP8/DCP8/DP1/PP1 and EP on each engine. Use Dynamo frontend/native sidecars,
vllm-rs gRPC, NIXL push/UCX for P-to-D, and MooncakeStore for Prefill L2/L3.
The Store uses its default content-hash retention and capacity eviction;
`lookup_timeout_s=30.0` remains explicit. Stable session IDs are optional for
Dynamo affinity and are not required to enable Store offload.

Preserve the K3.1 production weights, four-token DSpark, quantization,
scheduler parameters and graph sizes. Dynamo uses the DS pinned
`1.6.0.dev20261010` wheels, fastokens and an 8,000,000,000-byte tokenizer cache.
Video support is outside this experiment. The full launch package is
`notes/vllm-pd/kimi3.1/experiment-b300-1p1d-dynamo-20261203` in ai-infra.

Local static checks and CPU source argument parsing cover the preparation.
No remote service, container inference, GPU transport or performance run has
been executed. AI assistance was used to prepare and revert the changes.
