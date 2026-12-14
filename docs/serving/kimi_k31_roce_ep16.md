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
