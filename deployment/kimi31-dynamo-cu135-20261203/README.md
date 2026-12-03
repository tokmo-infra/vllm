# Kimi K3.1 Dynamo native sidecar + Mooncake

This branch adds the opt-in Mooncake request handoff in commit
`234b9dd637c67fad338c280f4ae4d80da305b386` on the official cu135 source
`1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84`. KDA session_latest remains reverted.
The default MooncakeStore retention is unchanged.

[Launch package](experiment/README.md) targets P92 + D93, 16 B300 GPUs,
TP8/DCP8/DP1/PP1, with the production Kimi weights and four-token DSpark.
The engine entrypoint verifies and installs one Python source overlay in the
container's writable layer. The official image digest stays pinned; native
sidecars, Rust binaries and CUDA kernels are unchanged.

The archived package contains launch templates, generated commands, the exact
source overlay, required baseline/registry receipts and validation reports.
Large reusable `wheels/` and `bin/` assets are excluded from Git. Restore those
two directories from the pinned DS Dynamo package (or the complete ai-infra
experiment package), then verify `experiment/SHA256SUMS` before deployment.
Superseded image-source extracts and old launch snapshots remain in ai-infra.

Run `python3 -B ops/validate_static.py` from `experiment/` after restoring the
binary assets. See [commands](experiment/COMMANDS.md) for CPU-only container
checks and the deployment sequence. All role scripts default to dry-run.

Validation: 241 related CPU tests passed, with local mock-worker teardown
warnings recorded in [the receipt](experiment/validation/mooncake-handoff.json).
No GPU RDMA, native gRPC end-to-end inference or performance run was executed.
AI assistance was used to implement and validate these changes.
