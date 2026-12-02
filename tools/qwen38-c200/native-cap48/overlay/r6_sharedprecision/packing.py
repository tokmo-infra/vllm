# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bind read-only CUTLASS weights; save globals before ModelOpt folds them."""

H, INTERMEDIATE, EXPERTS, TOPK = 2560, 640, 512, 10
MAX_WORLD = 16
MAX_LOCAL_EXPERTS = 256


def local_experts(world):
    if not 2 <= world <= MAX_WORLD or EXPERTS % world:
        raise ValueError(f"Unsupported native EP size: {world}")
    local = EXPERTS // world
    if local > MAX_LOCAL_EXPERTS:
        raise ValueError("Local experts exceed native table capacity")
    return local


def linear_expert_map(rank, world):
    local = local_experts(world)
    if not 0 <= rank < world:
        raise ValueError("Rank outside native EP group")
    start = rank * local
    return [-1] * start + list(range(local)) + [-1] * (EXPERTS - start - local)


def layer_bytes(local):
    return (2 + 2 * local) * 4, local * 3 * INTERMEDIATE * H * 9 // 16


def validate_tensors(tensors, device):
    if any(
        tuple(t.shape) != shape
        or t.dtype != dtype
        or t.device != device
        or not t.is_contiguous()
        for t, shape, dtype in tensors
    ):
        raise ValueError("Unexpected shape/dtype/storage for Qwen CUTLASS NVFP4")


def alias_weights(layer, local):
    import torch

    w13, w2 = layer.w13_weight, layer.w2_weight
    s13, s2 = layer.w13_weight_scale, layer.w2_weight_scale
    tensors = (
        (w13, (local, 2 * INTERMEDIATE, H // 2), torch.uint8),
        (w2, (local, H, INTERMEDIATE // 2), torch.uint8),
        (s13, (local, 2 * INTERMEDIATE, H // 16), torch.float8_e4m3fn),
        (s2, (local, H, INTERMEDIATE // 16), torch.float8_e4m3fn),
    )
    validate_tensors(tensors, w13.device)
    if any(t.data_ptr() % (16 if t.dtype == torch.uint8 else 4) for t, _, _ in tensors):
        raise ValueError("Stock weights or scales do not meet native load alignment")
    return (w13, s13), (w2, s2)


def save_raw_globals(author, runner, rank, world, *, preprocessed):
    import torch

    layer = runner.routed_experts
    quant = layer.quant_method
    local = local_experts(world)
    expected_map = linear_expert_map(rank, world)
    if (
        type(quant).__name__ != "ModelOptNvFp4FusedMoE"
        or preprocessed
        or quant.nvfp4_backend.name != "FLASHINFER_CUTLASS"
        or quant.use_a16
        or quant.per_token_activation
        or not quant.moe.is_act_and_mul
        or layer.activation.name != "SILU"
        or layer.apply_router_weight_on_input
        or any(
            getattr(layer, name) is not None
            for name in ("swiglu_limit", "swiglu_alpha", "swiglu_beta")
        )
        or runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or layer.expert_map_manager.num_fused_shared_experts != 0
        or layer.expert_map is None
        or layer.expert_map.tolist() != expected_map
    ):
        raise ValueError("Unsupported raw checkpoint, router or expert placement")
    alias_weights(layer, local)  # Shapes and dtypes survive the stock permutation.
    g13, g2 = layer.w13_weight_scale_2, layer.w2_weight_scale_2
    a13, a2 = layer.w13_input_scale, layer.w2_input_scale
    validate_tensors(
        (
            (g13, (local, 2), torch.float32),
            (g2, (local,), torch.float32),
            (a13, (EXPERTS, 2), torch.float32),
            (a2, (EXPERTS,), torch.float32),
        ),
        layer.w13_weight.device,
    )
    with torch.no_grad():
        if not torch.allclose(g13[:, 0], g13[:, 1], rtol=1e-5, atol=1e-8) or not all(
            bool((t.isfinite() & (t > 0)).all()) for t in (g13, g2, a13, a2)
        ):
            raise ValueError("Invalid calibration or unequal gate/up global scales")
        # The small output does not retain any raw parameter.
        return author.nvfp4_global_scales(
            float(a13.max()), float(a2.max()), g13[:, 0], g2
        )
