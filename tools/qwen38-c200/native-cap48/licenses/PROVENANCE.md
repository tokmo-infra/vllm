# CAP48 source notices

- kernel/sm120_fp4.py and the main kernel/sm120_fp4_mega_moe.cu derive from
  YijiaZhao/megamoe_basedondeepgemm at
  167910dcbeecbafc967a5206e6f1e475c9530280, under the accompanying
  DeepGEMM MIT license, Copyright (c) 2025 DeepSeek. Derived changes include
  NVFP4 geometry ABI 3 (top-k16/K128 tail), the stock precision boundaries,
  and the packed CUTLASS layout alias. ABI 3 generalizes linear expert partitioning.
- The CUDA source's marked transport probe was ported from FlashInfer's
  cake_sm120_megamoe_binding.cu (Apache-2.0, FlashInfer team © 2026). Matching
  source is present in FlashInfer at 1658f0bf02b65fe9a71862286f6da546d0fce890.
  The upstream Apache license and NOTICE are included. The build does not
  enable GIN or distribute FlashInfer source, wheel, CUTLASS or JIT objects.
- The vLLM role overlay derives from the dev06 D stack on bd75f7ecd, under
  the accompanying vLLM Apache-2.0 license; see the preserved file notices.
  Local CAP48 integration, build/control tooling, layout and geometry
  additions retain these upstream notices. Confirm the local contributions'
  redistribution clearance with the release owner before publication.
- Toolchain/runtime (PyTorch, NVIDIA CUDA, NCCL and the base image) and any
  operator-provided stock FlashInfer artifacts retain their own terms. This
  directory does not claim to be the base image's SBOM or grant rights to
  distribute external dependencies, models or caches.
