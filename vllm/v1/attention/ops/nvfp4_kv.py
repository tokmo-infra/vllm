# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page ABI shared by the FlashInfer and QSA slot-mapping writers/readers."""

from dataclasses import replace

import torch

from vllm.utils.torch_utils import (
    get_dtype_size,
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.kv_cache_interface import AttentionSpec


def nvfp4_kv_spec(spec: AttentionSpec) -> AttentionSpec:
    if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
        return spec
    hs_k = nvfp4_kv_cache_full_dim(spec.head_size)
    hs_v = nvfp4_kv_cache_full_dim(spec.head_size_v)
    assert hs_k == hs_v, "nvfp4 with asymmetric K/V head sizes not yet supported"
    return replace(
        spec,
        num_head_slots=2 * spec.num_kv_heads,
        state_content_bytes=hs_k * get_dtype_size(spec.dtype),
    )


_KVPair = tuple[torch.Tensor, torch.Tensor]


def nvfp4_kv_views(
    kv_cache: torch.Tensor, num_kv_heads: int
) -> tuple[_KVPair, _KVPair, str]:
    """Views of NVFP4 pages laid out as [K data | K scale | V data | V scale]."""
    num_blocks, num_slots, block_size, full_dim = kv_cache.shape
    hnd = kv_cache.stride()[1:] == (block_size * full_dim, full_dim, 1)
    if not hnd and kv_cache.stride()[1:] != (full_dim, num_slots * full_dim, 1):
        raise ValueError(f"NVFP4 KV pages must be dense, got {kv_cache.stride()}")
    dims = (num_kv_heads, block_size) if hnd else (block_size, num_kv_heads)
    side_size = num_kv_heads * block_size * full_dim
    (k_data, k_scale), (v_data, v_scale) = (
        nvfp4_split_data_scale(
            kv_cache.as_strided(
                (num_blocks, *dims, full_dim),
                (kv_cache.stride(0), dims[1] * full_dim, full_dim, 1),
                kv_cache.storage_offset() + side * side_size,
            )
        )
        for side in range(2)
    )
    return (k_data, v_data), (k_scale, v_scale), "HND" if hnd else "NHD"
