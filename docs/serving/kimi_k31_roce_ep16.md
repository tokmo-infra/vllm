# Kimi K3.1 Pro EP16 decode experiment

This branch targets two B300 servers with eight GPUs in each NVLink domain.
Each node owns one TP8 and DCP8 group. The expert group spans sixteen ranks.
The node-local kernel consumes tokens from both hosts. A paired RoCE transfer
sends packed remote inputs and returns partial BF16 outputs. The source rank
adds the two contributions and runs the shared expert once.

## Experiment setup

Build the pinned DeepGEMM dependency with the CMake option
`K31_EP16_GRAPH_RESET=ON`. If you supply your own source directory, apply the
fixed-cost patch first, followed by `deepgemm_mega_moe_replay_reset.patch`.
The second patch clears stale peer readiness when a graph reuses a grid ID.

Enable the experimental path only on the two decode hosts.

- Set `K31_EP16_HOSTS` to two comma-separated IPv4 addresses in EP rank order.
  Each process checks the corresponding address against `VLLM_HOST_IP`.
  Leaving the variable unset preserves the standard path.
- Set `K31_HCAS` to eight comma-separated mlx5 device indices in local CUDA
  device order. Pair the GPU and HCA order on the remote node. The tested
  transport uses port 1, GID index 3, traffic class 106 and one queue pair.
- Use `deep_gemm_mega_moe`, EP, DP2, local DP1, TP8 and DCP8. Serve two API
  processes on the head. Start the second host at DP rank 1 in headless mode.
  Limit each group to 256 sequences and 2048 batched tokens.
- Use the production TP8, DCP8 and EP8 settings on each independent prefill
  host. Both ends must agree on the KV layout and prefix match unit.

## Validation limits

The supported shape is K3.1 with 896 routed experts, top 16, hidden size
3584 and the tested FP8/FP4 MegaMoE kernel. Do not mix this branch with
a different expert mapping or enable it on a shared worker.

The measured run used an isolated deployment overlay with fixed addresses.
The source integration adds an opt-in switch and address checks.

## Reproducing the measured files

The replay tool reconstructs the tested source files in an empty destination.
It verifies the input source, patch and template SHA-256 digests, substitutes
the two host addresses locally, and compiles the generated Python files for
syntax checks. It does not start workers or require a GPU.

Use the source checkout containing this document. Supply the SM100 SiTU
header from the DeepGEMM revision pinned in the manifest after applying the
fixed-cost patch and before applying the replay reset. Keep the output
directory outside the checkout. Provide the two host IPs in EP rank order.

```bash
tool=tools/ep_kernels/k31_ep16/replay.py
.venv/bin/python "$tool" decode-dp2 --header "$HEADER" \
    --hosts "$FIRST_HOST" "$SECOND_HOST" --destination "$OUTPUT/decode"
.venv/bin/python "$tool" prefill-dep8-dwdp --header "$HEADER" \
    --destination "$OUTPUT/prefill"
.venv/bin/python "$tool" probes --destination "$OUTPUT/probes"
```

| Profile | Files reconstructed |
| --- | --- |
| `decode-dp2` | DP2 with TP8 and DCP8 per node, EP16 across both nodes |
| `decode-dp4` | DP4 with TP4 and DCP4 per group, EP16 across both nodes |
| `decode-dp4-fold` | DP4 with the KV layout adapter for TP8 prefill |
| `decode-dep16` | One attention rank per GPU, with EP16 and a KV adapter |
| `prefill-dep8-dwdp` | DEP8, dense weight sharding and prefetch, and KV transfer |
| `probes` | Six standalone operator and layer benchmark scripts |

Each model profile emits files relative to the vLLM package directory.
The measured patches assume the original production source underneath
the overlay. Use one profile at a time in an isolated test deployment.
The historical decode overlays enter the wide path unconditionally.
Some KV adapters also write layout diagnostics under `/runtime`. Keep that
directory private. The benchmark scripts expect a model under `/model`,
a writable `/work`, and distributed launch parameters. The archive contains
no weights, host addresses, driver settings or benchmark traffic.

## Prefill lookup experiments

Use the current branch on both prefill instances. Keep their TP8, DCP8 and EP8
layout, the decode deployment and the workload fixed. The historical overlays
above can replace the new connector code. Check the imported package and any
mounted Python overrides before testing. The controls below are opt-in and
apply to asynchronous Mooncake Store requests with retention `all`.

Pass the original prefill `--kv-transfer-config` JSON separately for each
instance. Keep the input and output private. The tool writes the full settings
to stdout and leaves endpoints, RPC timeout, arrival prefetch and KV layout
unchanged.

```bash
umask 077
tool=tools/ep_kernels/k31_ep16/prefill_config.py
for profile in control uncapped ttl uncapped-ttl priority poll combined
do
    python3 "$tool" "$profile" < "$PREFILL_KV_JSON" > "$PRIVATE_DIR/$profile.json"
done
```

| Profile | Outstanding jobs | Result TTL | FCFS window | Transfer polling |
| --- | ---: | ---: | ---: | --- |
| `control` | 64 | 2 s | 0 | off |
| `uncapped` | Unlimited | 2 s | 0 | off |
| `ttl` | 64 | 5 s | 0 | off |
| `uncapped-ttl` | Unlimited | 5 s | 0 | off |
| `priority` | Unlimited | 5 s | 32 | off |
| `poll` | Unlimited | 5 s | 0 | on |
| `combined` | Unlimited | 5 s | 32 | on |

Start with `control` and `uncapped`. Only the Store child's
`lookup_max_outstanding` changes. Zero removes the admission cap on ordinary
async lookups. The single REQ socket still serves one RPC at a time. This
follows [upstream admission](https://github.com/vllm-project/vllm/blob/c4c965a46504f71201084c4001657582f43a0e6c/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py#L3013-L3022).
[Upstream timeout handling](https://github.com/vllm-project/vllm/blob/c4c965a46504f71201084c4001657582f43a0e6c/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py#L3075-L3105)
can turn queue expiry into a miss. This branch keeps the RPC deadline anchored
at dispatch for async requests. Queued work returns `None` until ready.
Actual RPC failures and an open breaker can still cause recomputation.
Uncapped submission can increase memory use and queue residence indefinitely
under sustained overload. A client deadline can expire during that wait.

Use `ttl` or `uncapped-ttl` to isolate completed-result reuse at each limit.
The Store child's `lookup_prefetch_ttl_s` starts when the RPC completes.
Reads do not extend it. A different token or hash signature triggers a fresh
query. Check for stale hits, failed loads and recomputation if eviction is high.

Compare `priority` and `poll` separately against `uncapped-ttl` before combining
them. Their switches live in the outer MultiConnector extra config.

- `lookup_ready_window` scans up to 32 contiguous, unstarted FCFS peers. The
  oldest stays first. Valid positive hits expiring within
  `lookup_ready_margin_s` (1.25 s) move ahead of other peers. The default
  window is zero.
- `enable_transfer_polling` enables the optional backport of
  [vLLM #69701](https://github.com/vllm-project/vllm/pull/69701).
  Check for `KV transfer polling active=True` on every worker. It requires
  compatible child connectors, one pipeline stage and a generation runner.
  Completions travel with eligible model outputs. Polling cannot create
  scheduler capacity or preempt a running GPU step.

### Reading the counters

All profiles request cumulative counters every 30 seconds when active.
Compare deltas per process over matched dataset progress and cache state.
Keep client concurrency, active sessions and the warmup cutoff identical.

- `Mooncake lookup counters` reports submission attempts rejected by the cap
  (`slot_full`) and repeated checks of pending jobs (`pending`). A decrease
  in either count alone does not establish faster service. Divide
  `queue_wait_us_sum` by `dispatched` and `rpc_us_sum` by `rpc_completed`
  for separate mean durations in microseconds. `queued_beyond_rpc_budget`
  counts dispatched jobs whose wait exceeded the configured RPC interval.
  Check `rpc_errors`, `rpc_timeouts` and `breaker_skipped` alongside hit rate.
- Compare `expired_unread`, `expired_after_read`, `signature_changed`,
  `submitted` and `consumed` to detect repeated work. Zero-valued counters
  can be absent.
- `KV admission counters` measures scheduler-observed completion to admission.
  Divide `ready_wait_us_sum` by `ready_scheduled`. Check `ready_wait_ge_1s`
  and `reordered_steps`. Time before the scheduler receives the notification
  is outside this interval.

Check user-visible TTFT percentiles, request timeouts, total TPM, TPOT,
cache hit rate, load failures and process memory together. Stop an arm if its
queue keeps growing or errors increase. Restore the original prefill JSON to
disable all experiment switches and counters.
