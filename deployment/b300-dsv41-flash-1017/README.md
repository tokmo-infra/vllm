# Flash 1017 on B300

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
