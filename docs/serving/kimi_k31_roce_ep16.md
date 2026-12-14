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
The source integration adds an opt-in switch and address checks. The
inference-engine experimental branch contains the measured implementation,
patch checksums and the separate historical profiles.
