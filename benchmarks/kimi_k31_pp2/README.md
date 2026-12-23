# Kimi K3.1 PP2 experiment

The experiment starts at `1ef46849415314895491719962caac88166f08e4`. This branch archives two runtime changes and two optional profiling patches. It is scoped to an isolated PP2 deployment.

## Runtime changes

The DCP candidate packer widens the row to 64 bits before multiplying by the logit stride. With a stride of 1,049,088 elements, row 2,048 exceeds the signed 32-bit offset range. A four-token draft can reach this region with 410 requests in a single verification batch. Graph padding also affects the row count.

The sparse indexer sizes temporary decode logits for the local DCP shard. For CUDA, MXFP4 indexing, DCP8, interleave one, a global context limit of 1,048,576 and no PCP or candidate blocks, each rank owns at most 131,072 positions. The scratch width rounds up to 132,096. This changes the temporary tensor and profiling estimate while keeping global IDs, prefill and the global context limit intact. The experimental guard is based on the configuration and can match other models. Long-context accuracy and other model families remain unverified.

## Workload

Use a single two-stage instance across two eight-GPU nodes. Each stage uses TP8, DCP8, EP8 with DeepGEMM MegaMoE. Set `VLLM_PP_LAYER_PARTITION=48,45` and `VLLM_XPU_PP_MICROBATCH=0`. Use `nvfp4_ds_mla` for the target KV cache, `mxfp4` for the indexer, and the DSpark draft with its own automatic cache dtype. Keep 8,192 scheduled tokens and a 1,024-sequence ceiling. A batch of N requests with K draft tokens needs N × (K + 1) verification rows.

Compare K=4 with K=2 using matched synthetic prompts of 2,048 tokens, 1,536 generated tokens, temperature 0.1, top-p 0.95, a per-request cache salt and a fixed seed per prompt. Count output tokens received by the client. Separate whole-batch throughput from a common interval in which every request is generating with no new prompt work. Report waiting requests, preemptions, TTFT and time per output token with the rate. A request-ID copy probe checks for cross-request mixing. Output quality requires a separate evaluation.

## Optional instrumentation

Both patches are stored outside the runtime. Apply each separately in a disposable checkout. Check the patch from the repository root before applying it.

```sh
git apply --check benchmarks/kimi_k31_pp2/sweep.patch
git apply --check benchmarks/kimi_k31_pp2/fp8.patch
```

* `sweep.patch` exposes the two existing PP scheduling cadences at idle boundaries. Mount a local `/run/k31-test/mode` on each host and switch them together only when both queues are empty. Use `1 off` for serial or `2 off` for interleaving. A label such as `serial256r1` in place of `off` enables CUDA events and requires a writable `/lab/timings` directory. Do not include timed probes in the primary throughput results.
* `fp8.patch` preserves an earlier FP8, EP-disabled experiment with alternate full-decode graphs. Use `K31_AB_LAB=1` only in that setup. The per-host `/lab/mode` selects `stock`, `dsa`, `moe`, or `wide`. Switch both hosts together between batches. The wide path passes intermediate states between stages. Capturing additional graphs consumes memory.

Neither patch is needed to run the K=2 configuration. The branch excludes deployment credentials, machine-specific launch files and traffic logs.
