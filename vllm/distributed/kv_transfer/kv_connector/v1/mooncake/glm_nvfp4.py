# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Transport contract for GLM's mixed-format NVFP4 MLA cache."""

import json
from collections.abc import Mapping, Sequence
from math import prod

import torch

from vllm.config.glm_mla_kv import GLM_NVFP4_MLA, GLM_NVFP4_ROW_BYTES
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    group_kernel_blocks,
)

RECOVERSSM_PAYLOAD = "kda_recoverssm_persistent_v1"
GLM_INDEXER_SCALE_BYTES = 4
GLM_INDEXER_STATE_BYTES = 128 + GLM_INDEXER_SCALE_BYTES


def uses_multiple_cache_arenas(config: KVCacheConfig) -> bool:
    """Arena 0 is the legacy pool, even if no transferable group uses it."""
    return any(
        getattr(entry, "arena_id", 0) != 0
        and not getattr(entry, "host_resident", False)
        for entries in (config.kv_cache_groups, getattr(config, "kv_cache_tensors", ()))
        for entry in entries
    )


def validate_cache_arenas(
    config: KVCacheConfig,
    groups: Sequence[KVCacheGroup],
    caches: Mapping[str, torch.Tensor | Sequence[torch.Tensor]],
) -> None:
    """Check that transferred views match their block-table arena's backing."""
    expected = {
        name: group.arena_id
        for group in groups
        if not group.host_resident
        for name in group.layer_names
    }
    placements: dict[str, int] = {}
    for tensor in getattr(config, "kv_cache_tensors", ()):
        if getattr(tensor, "host_resident", False):
            continue
        for name in tensor.layers:
            if name not in expected:
                continue
            arena = getattr(tensor, "arena_id", 0)
            if expected[name] != arena:
                raise ValueError(f"KV layer {name} does not match its group's arena")
            placements[name] = arena
    if missing := expected.keys() - placements.keys():
        raise ValueError(f"Missing KV arena placements for layers: {sorted(missing)}")

    allocations: dict[int, tuple[int, int]] = {}
    for name, arena in placements.items():
        value = caches.get(name)
        views = (value,) if isinstance(value, torch.Tensor) else value
        if not views:
            raise ValueError(f"Missing KV cache views for arena layer {name}")
        for view in views:
            storage = view.untyped_storage()
            base = storage.data_ptr()
            extent = (base, base + storage.nbytes())
            if not base or extent[1] <= base:
                raise ValueError(f"Empty KV backing allocation for arena {arena}")
            if allocations.setdefault(arena, extent) != extent:
                raise ValueError(f"KV arena {arena} has inconsistent backing storage")

    extents = sorted(allocations.values())
    if any(end > next_base for (_, end), (next_base, _) in zip(extents, extents[1:])):
        raise ValueError("KV arenas have overlapping backing storage")


def is_glm_nvfp4_mla(spec: KVCacheSpec) -> bool:
    return getattr(spec, "cache_dtype_str", None) == GLM_NVFP4_MLA


def group_layer_specs(group: KVCacheGroup) -> dict[str, KVCacheSpec]:
    return group.kv_cache_specs


def glm_pooled_store_views(
    group: KVCacheGroup, hash_block_size: int
) -> dict[str, tuple[int, int]]:
    """Return (tokens per pool, bytes per state) for aligned indexer views."""
    specs = group_layer_specs(group)
    if not any(is_glm_nvfp4_mla(spec) for spec in specs.values()):
        return {}
    return {
        name: (spec.tokens_per_state, spec.state_content_size_bytes)
        for name, spec in specs.items()
        if isinstance(spec, MLAAttentionSpec)
        and spec.cache_role == SparseCacheRole.INDEXER
        and spec.num_heads == 1
        and spec.dtype == torch.uint8
        and spec.state_content_size_bytes == GLM_INDEXER_STATE_BYTES
        and isinstance(spec.tokens_per_state, int)
        and spec.tokens_per_state > 1
        and spec.block_size % spec.tokens_per_state == 0
        and hash_block_size % spec.tokens_per_state == 0
    }


def has_glm_nvfp4_mla(groups: Sequence[KVCacheGroup]) -> bool:
    return any(
        is_glm_nvfp4_mla(spec)
        for group in groups
        for spec in group_layer_specs(group).values()
    )


def _recoverssm_persistent_bytes(spec: MambaSpec, enabled: bool) -> int | None:
    if spec.mamba_type != MambaAttentionBackendEnum.GDN_ATTN:
        return None
    if not enabled:
        if len(spec.shapes) == 4:
            raise ValueError(
                "Four-state GDN requires an explicit KDA RecoverSSM config"
            )
        return None
    if len(spec.shapes) == len(spec.dtypes) == 2:
        # Current KDA keeps speculative verify records outside the KV page.
        conv, recurrent = spec.shapes
        if (
            len(conv) != 2
            or len(recurrent) != 3
            or recurrent[1] != recurrent[2]
            or any(dim <= 0 for shape in spec.shapes for dim in shape)
        ):
            raise ValueError("Unsupported KDA RecoverSSM state layout")
        return spec.real_page_size_bytes
    if len(spec.shapes) != 4 or len(spec.dtypes) != 4:
        raise ValueError("KDA RecoverSSM requires conv, recurrent, correction and kg")
    conv, recurrent, correction, kg = spec.shapes
    if (
        len(conv) != 2
        or len(recurrent) != 3
        or len(correction) != 3
        or any(dim <= 0 for shape in spec.shapes for dim in shape)
        or recurrent[0] != correction[0]
        or recurrent[1:] != (correction[2], correction[2])
        or kg != (correction[0], correction[1], 2 * correction[2])
        or spec.dtypes[2] != torch.float32
        or spec.dtypes[3] not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        raise ValueError("Unsupported KDA RecoverSSM state layout")
    return sum(
        round_up(prod(shape) * dtype.itemsize, spec.state_alignment)
        for shape, dtype in zip(spec.shapes[:2], spec.dtypes[:2], strict=True)
    )


def has_recoverssm_payload(groups: Sequence[KVCacheGroup], enabled: bool) -> bool:
    sizes = [
        _recoverssm_persistent_bytes(spec, enabled)
        for group in groups
        for spec in group_layer_specs(group).values()
        if isinstance(spec, MambaSpec)
    ]
    # Validate every Mamba layer before enabling a transport path.
    return any(size is not None for size in sizes)


def glm_layout_manifest(
    groups: Sequence[KVCacheGroup], *, recoverssm: bool = False
) -> str:
    """Ordered block-table groups with a format signature for every layer."""
    from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group

    def layer_format(spec: KVCacheSpec, group: KVCacheGroup) -> tuple:
        common = (type(spec).__name__, spec.block_size, spec.dcp_sharded)
        if isinstance(spec, AttentionSpec):
            return common + (
                getattr(spec, "cache_dtype_str", None),
                str(spec.dtype),
                spec.kv_quant_mode.name,
                spec.num_heads,
                spec.head_size,
                spec.head_size_v,
                str(spec.tokens_per_state),
                spec.state_content_size_bytes,
                getattr(spec, "sliding_window", None),
            )
        if isinstance(spec, MambaSpec):
            signature: tuple = common + (
                spec.mamba_type.name,
                is_mamba_prefix_caching_group(group),
                spec.state_alignment,
                spec.shapes,
                tuple(map(str, spec.dtypes)),
                spec.tp_replicated,
            )
            persistent_bytes = _recoverssm_persistent_bytes(spec, recoverssm)
            if persistent_bytes is not None:
                signature += (RECOVERSSM_PAYLOAD, persistent_bytes)
            return signature
        raise ValueError(f"{GLM_NVFP4_MLA} does not support {type(spec).__name__}")

    return json.dumps(
        [
            (
                group.role.value,
                group.prefix_replay_tokens,
                {
                    name: layer_format(spec, group)
                    for name, spec in group_layer_specs(group).items()
                },
            )
            for group in groups
        ],
        sort_keys=True,
        separators=(",", ":"),
    )


def glm_nvfp4_page_view(
    cache: torch.Tensor, spec: KVCacheSpec, num_blocks: int
) -> torch.Tensor:
    """Validate the runtime byte layout and expose each manager page as a view."""
    if (
        not isinstance(spec, MLAAttentionSpec)
        or spec.num_heads != 1
        or spec.head_size != 512
        or spec.head_size_v != 0
        or spec.tokens_per_state != 1
        or spec.state_content_size_bytes != GLM_NVFP4_ROW_BYTES
        or spec.dtype not in (torch.uint8, torch.int8)
        or cache.dtype != spec.dtype
        or cache.ndim != 4
        or cache.shape[1] != 1
        or cache.shape[0] <= 0
        or cache.shape[2] <= 0
        or cache.shape[-1] != GLM_NVFP4_ROW_BYTES
        or num_blocks <= 0
        or cache.shape[0] % num_blocks != 0
        or cache.shape[0] * cache.shape[2] != num_blocks * spec.block_size
    ):
        raise ValueError(
            f"{GLM_NVFP4_MLA} requires [blocks, 1, tokens, 304] byte views: "
            f"got {tuple(cache.shape)}, {cache.dtype}"
        )
    grouped = group_kernel_blocks(cache, num_blocks)
    page_bytes = spec.block_size * GLM_NVFP4_ROW_BYTES
    if not grouped[0].is_contiguous() or grouped.stride(0) < page_bytes:
        raise ValueError(f"{GLM_NVFP4_MLA} requires contiguous, non-overlapping pages")
    return grouped.view(num_blocks, spec.block_size, GLM_NVFP4_ROW_BYTES)


def glm_transfer_page_view(
    cache: torch.Tensor, spec: KVCacheSpec, num_blocks: int, *, recoverssm: bool = False
) -> torch.Tensor:
    """Expose one contiguous logical payload per manager block, excluding padding."""
    if is_glm_nvfp4_mla(spec):
        return glm_nvfp4_page_view(cache, spec, num_blocks)

    persistent_bytes = None
    if isinstance(spec, AttentionSpec):
        page_bytes = spec.unpadded_page_size_bytes
        if (
            num_blocks <= 0
            or cache.ndim != 4
            or cache.dtype != spec.dtype
            or cache.shape[1] != spec.num_heads
            or cache.shape[-1] * cache.element_size() != spec.state_content_size_bytes
            or cache.shape[0] * cache.shape[2] != num_blocks * spec.num_states
            or cache.shape[0] % num_blocks != 0
            or (
                cache.shape[0] != num_blocks
                and (spec.tokens_per_state != 1 or spec.num_heads != 1)
            )
        ):
            raise ValueError(f"Mooncake {GLM_NVFP4_MLA}: unsupported attention view")
        cache = group_kernel_blocks(cache, num_blocks)
    elif isinstance(spec, MambaSpec):
        # The runner exposes one raw byte view for all recurrent states.
        page_bytes = spec.real_page_size_bytes
        if cache.dtype not in (torch.int8, torch.uint8):
            raise ValueError(f"Mooncake {GLM_NVFP4_MLA} requires a raw Mamba byte view")
        persistent_bytes = _recoverssm_persistent_bytes(spec, recoverssm)
    else:
        raise ValueError(f"Mooncake {GLM_NVFP4_MLA}: unsupported KV spec {spec}")

    if (
        num_blocks <= 0
        or page_bytes <= 0
        or cache.ndim < 2
        or cache.shape[0] != num_blocks
        or not cache[0].is_contiguous()
        or cache[0].nbytes != page_bytes
        or cache.stride(0) * cache.element_size() < page_bytes
    ):
        raise ValueError(
            f"Mooncake {GLM_NVFP4_MLA} requires contiguous per-layer pages"
        )
    if persistent_bytes is not None:
        # Match MambaBase.bind_kv_cache(): conv and recurrent are the contiguous
        # byte prefix of the raw layer page. Keep the full physical block stride.
        return cache.view(num_blocks, page_bytes)[:, :persistent_bytes]
    return cache
