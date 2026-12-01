# Kimi K3 specialized decode low-latency options

Set `VLLM_KIMI_K3_LOW_LATENCY_DECODE=1` before starting a Kimi K3.1 decode
worker using the specialized backend. The default is `0`. Restart the worker
when changing it: several kernel policies are selected at import time.

This backport of [PR #69998](https://github.com/vllm-project/vllm/pull/69998)
adds the TP8/DCP8 verify-step options for DSpark with four draft tokens:
DCP indexer and top-k exchange, query ordering, KDA, output projection, and
TP8/DCP8 target-logits gather. Some kernels change reduction order. B300 model
accuracy, correctness and throughput have not been validated on this branch.

With `nvfp4_ds_mla` KV, the sparse attention selector keeps the NVFP4 path;
the unused TCS sparse-attention kernels and DCP16-only additions are excluded
from this backport. DCP8 value spread and the other eligible policies apply. The 480-row wide-decode limit and several TP8/DCP8 policies were
already present in the production base and are not new gains from this backport.

The experimental deployment enables this flag on decode workers only. It keeps
TP8/DCP8/EP8 with DP1 per node. The PR's DP>1 hybrid EP schedule is outside this
backport; this flag does not enable it or span EP over RoCE.

To disable the optional paths, set the flag to `0` and restart. Kernel policies
that are not controlled by this flag require reverting this optimization commit
for a complete code-level comparison. Compile-cache deduplication from #69669
is not included.
