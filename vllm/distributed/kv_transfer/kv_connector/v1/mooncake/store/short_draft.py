# SPDX-License-Identifier: Apache-2.0
"""Direct Mooncake scatter/gather for leased A019 short draft slabs."""

from math import isfinite

import torch

from vllm.v1.core.a019_short_pages.binding import (
    HISTORY as BRIDGE_HISTORY,
    PAGE as BRIDGE_TILE,
    PMU as BRIDGE_LOGICAL,
    TOKEN_BYTES,
    Part,
    store_value,
    unpack_binding,
)

from .layout import RankLocalStoreLayout

FLAG = "QWEN38_DRAFT_SHORT_STORE"
SCHEMA = "draft-short-page-v2"


def enabled(env):
    value = env.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


def certify_part(gid, group, specs, caches, owners, sliding_window_type):
    """Describe the exact GPU allocation; never infer rows from target pages."""
    names = tuple(sorted(specs))
    if set(names) != set(group.layer_names) or not (
        len(names) in (2, 3)
        and not group.host_resident
        and not group.is_eagle_group
        and group.enable_kv_transfer
    ):
        raise ValueError(f"{SCHEMA}: invalid draft group {gid}")
    part = None
    geometry = None
    scales = []
    for layer, name in enumerate(names):
        spec, view, owner = specs[name], caches[name], owners[name]
        if not (
            type(spec) is sliding_window_type
            and spec.is_draft
            and spec.prefix_cacheable
            and spec.extra_retained_tokens == spec.prefix_replay_tokens == 0
            and int(spec.kv_quant_mode) == 1
            and not isinstance(view, list)
            and view.is_cuda
            and view.dtype == torch.uint8
            and view.element_size() == 1
            and len(view.shape) == 4
            and (view.shape[1], view.shape[3]) == (8, 256)
            and owner.kv_cache_dtype == "fp8_e4m3"
            and owner.get_attn_backend().get_name() == "TRITON_ATTN"
            and all(
                isfinite(s) and s > 0
                for s in (owner._k_scale_float, owner._v_scale_float)
            )
        ):
            raise ValueError(f"{SCHEMA}: unsupported short draft view {name}")
        logical, tile, history = spec.block_size, view.shape[2], spec.sliding_window - 1
        actual_geometry = (logical, tile, history)
        if actual_geometry != (BRIDGE_LOGICAL, BRIDGE_TILE, BRIDGE_HISTORY):
            raise ValueError(
                f"{SCHEMA}: layout {actual_geometry} is not supported by the current "
                f"bridge {(BRIDGE_LOGICAL, BRIDGE_TILE, BRIDGE_HISTORY)}"
            )
        storage = view.untyped_storage()
        actual = Part(gid, names, storage.data_ptr(), storage.nbytes(), view.shape[0])
        if (
            (part is not None and (actual != part or actual_geometry != geometry))
            or tuple(view.stride()) != (actual.stride, 256, TOKEN_BYTES, 1)
            or view.data_ptr() != actual.base_addr + layer * tile * TOKEN_BYTES
        ):
            raise ValueError(f"{SCHEMA}: invalid compact BLNHC registration {name}")
        part = actual
        geometry = actual_geometry
        scales.append((owner._k_scale_float, owner._v_scale_float))
    return part, geometry, tuple(scales)


def add_short_regions(buffers, parts):
    """The physically separate draft slabs must not alias any main region."""
    for part in parts.values():
        base, size = part.base_addr, part.storage_bytes
        if any(
            base < other + length and other < base + size
            for other, length in buffers.items()
        ):
            raise ValueError(f"{SCHEMA}: short Store slab aliases another region")
        buffers[base] = size


class StoreLease:
    """Borrow scheduler-held refs for this transfer, never allocate or commit.

    Construction occurs inside the transfer job. Native job/receive completion
    lets the owner release the lease. Snapshots are scoped to one job, and
    validation below is not an allocator-side generation or cancellation check.
    """

    def __init__(self, request, *, receive):
        generation = request.draft_short_lease
        job_id = request.store_job_id
        if (
            type(generation) is not int
            # The native Store save ledger starts at zero. Receive epochs are
            # allocator generations and still must be strictly positive.
            or (receive and generation <= 0)
            or (not receive and (
                type(job_id) is not int or generation < 0 or generation != job_id
            ))
            or not isinstance(request.draft_short_bindings, dict)
        ):
            direction = "GET" if receive else "PUT"
            raise ValueError(
                f"{SCHEMA}: missing or wrong transfer lease generation for "
                f"{direction}, store_job_id={job_id!r}, lease={generation!r}, "
                f"has_bindings={isinstance(request.draft_short_bindings, dict)}"
            )
        self.generation = generation
        self.receive = receive
        self.packed = request.draft_short_bindings
        self.bindings = {}
        self.tiles = {}

    def verify_receive(self):
        # DraftLeases.receive_generation uses the earliest generation among
        # the armed bindings. On an aligned receive there is one per part.
        if (
            not self.receive
            or len(self.bindings) != 2
            or self.generation != min(b.generation for b in self.bindings.values())
        ):
            raise ValueError(f"{SCHEMA}: mismatched armed receive generation")

    def descriptors(self, part, logical_id, col, end):
        key = (part.group, logical_id)
        binding = self.bindings.get(key)
        if binding is None:
            try:
                packed = self.packed[part.group][logical_id]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{SCHEMA}: missing leased draft column {key}") from exc
            binding = unpack_binding(packed)
            if (binding.group, binding.logical_id, binding.col) != (*key, col):
                raise ValueError(f"{SCHEMA}: binding disagrees with this logical column")
            if self.receive and binding.readable[0] != binding.readable[1]:
                raise ValueError(f"{SCHEMA}: receive would overwrite readable history")
            self.bindings[key] = binding
        if binding.col != col:
            raise ValueError(f"{SCHEMA}: one logical ID used for different columns")
        # These intervals are the only addresses actually touched. Repeated use
        # of this same binding by boundary and normal PUT is allowed.
        for tile in binding.tiles:
            if tile is None:
                continue
            tile_key = (part.group, tile.physical_id)
            identity = (logical_id, binding.generation, tile.generation)
            if self.tiles.setdefault(tile_key, identity) != identity:
                raise ValueError(f"{SCHEMA}: aliased draft tile or generation")
        return store_value(binding, part, end, receive=self.receive)


class ShortDraftLayout(RankLocalStoreLayout):
    """Logical checkpoint key, resolved sizes and leased short GPU segments."""

    def __init__(self, metadata, hash_size, part, geometry):
        logical, self.tile_tokens, self.history_tokens = geometry
        if not (0 < hash_size <= logical and logical % hash_size == 0):
            raise ValueError(f"{SCHEMA}: hash unit must divide the logical Store page")
        super().__init__(metadata, logical, hash_size)
        self.part = part

    def prepare_values(self, chunks, block_ids, shard_ids):
        raise ValueError(f"{SCHEMA}: cannot build physical addresses without a lease")

    def prepare_leased(self, chunks, block_ids, shard_ids, lease, *, first_col=0):
        if chunks and not isinstance(lease, StoreLease):
            raise ValueError(f"{SCHEMA}: missing transfer lease")
        addrs, sizes, ids = [], [], []
        logical = self.block_size
        for (start, end), shard in zip(chunks, shard_ids, strict=True):
            col = start // logical
            idx = col - first_col
            if (
                shard != 0 or start < 0 or start % logical or end - start != logical
                or not 0 <= idx < len(block_ids) or block_ids[idx] <= 0
            ):
                raise ValueError(f"{SCHEMA}: invalid logical checkpoint")
            bid = block_ids[idx]
            desc = lease.descriptors(self.part, bid, col, end)
            a, n = zip(*desc, strict=True)
            if sum(n) != len(self.part.names) * self.history_tokens * TOKEN_BYTES:
                raise ValueError(f"{SCHEMA}: wrong checkpoint value length")
            addrs.append(list(a))
            sizes.append(list(n))
            ids.append(bid)
        return addrs, sizes, ids


def prepare_store_values(layout, chunks, ids, shards, lease):
    if isinstance(layout, ShortDraftLayout):
        return layout.prepare_leased(chunks, ids, shards, lease)
    return layout.prepare_values(chunks, ids, shards)


def validate_short_load(layout, chunks, token_len, boundary):
    if isinstance(layout, ShortDraftLayout) and (
        token_len <= 0 or token_len % layout.block_size
        or (boundary is not None and boundary != token_len)
        or chunks != [(token_len - layout.block_size, token_len)]
    ):
        raise ValueError(f"{SCHEMA}: receive must cover the same aligned draft window")
