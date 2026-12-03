# Kimi K3.1 Dynamo native sidecar + Mooncake

This branch adds the opt-in Mooncake request handoff in commit
`234b9dd637c67fad338c280f4ae4d80da305b386` on the official cu135 source
`1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84`. KDA session_latest remains reverted.
The default MooncakeStore retention is unchanged.

[Launch package](experiment/README.md) targets P92 + D93, 16 B300 GPUs,
TP8/DCP8/DP1/PP1, with the production Kimi weights and four-token DSpark.
The engine entrypoint verifies and installs one Python source overlay in the
container's writable layer. The official image digest stays pinned; native
sidecars use the official Dynamo 1.8.0.dev20261202 wheels; engine Rust binaries and CUDA kernels are unchanged.

The archived package contains launch templates, generated commands, the exact
source overlay, required baseline/registry receipts and validation reports.
Large reusable `wheels/` and `bin/` assets are excluded from Git. Restore those
two directories from the complete ai-infra experiment package; new wheel URLs
and hashes are in `experiment/reference/dynamo-wheel-lock.json`. Then verify `experiment/SHA256SUMS` before deployment.
Superseded image-source extracts and old launch snapshots remain in ai-infra.

Run `python3 -B ops/validate_static.py` from `experiment/` after restoring the
binary assets. See [commands](experiment/COMMANDS.md) for CPU-only container
checks and the deployment sequence. All role scripts default to dry-run.

Validation: 241 related CPU tests passed, with local mock-worker teardown
warnings recorded in [the receipt](experiment/validation/mooncake-handoff.json).
P92 + D93 were deployed. Real native gRPC/Mooncake PD requests, SSE, tool calls,
and a Store reload after GPU cache reset passed. Store keeps the live DS quotas:
L2 2,592 GiB; L3 49,160 GiB. The C160/A240 SWE768 second run and all 19 experiment
service containers were stopped at the user's request on December 3. The run
recorded 12,016 successes, one HTTP 400 and 240 cancellations; other services
and SSD files were preserved. The first run retained 768 HTTP 400 failures
caused by obsolete session_latest request-body fields, now removed. Dynamo
session affinity headers remain stable within each session and match DS.

[Matched-window comparison](experiment/validation/performance-comparison-20261203/performance.md)
uses minutes 21–31 after reaching C160 in both runs: mean TTFT improved 41.22%
and P99 improved 62.00%, while output TPM decreased 2.63% and mean TPOT increased
5.74%. This is a temporary sample before 40% progress, with different images and
L2 capacities; it does not establish a throughput gain or isolate Dynamo's cost.
AI assistance was used to implement and validate these changes.
