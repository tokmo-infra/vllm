# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DS4.1-1214 TP1/PP1 transfer ABI. Only called at worker initialization."""

import hashlib
import json
import os

ROOT = "ds1214lab17-kv21-"
ABI = "v1"  # bump if the meaning of bytes changes, even with identical shapes


def tag(mode):
    if mode not in ("fp4", "fp8"):
        raise ValueError(f"DS1214_KV_LAYOUT must be fp4 or fp8, got {mode!r}")
    return f"{ROOT}{ABI}-{mode}"


def digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def check_mode(configured):
    mode = os.getenv("DS1214_KV_LAYOUT", "")
    if configured and configured != tag(mode):
        raise ValueError(f"KV21 config {configured!r} != {tag(mode)}")
    if mode:
        tag(mode)
    return mode


def schema(groups, mode, *, ordered):
    # Mooncake group index and layer order affect object bytes. NIXL instead
    # matches regions by name and remaps group indices across peers.
    rows = []
    for g in groups:
        layers = []
        for name, s in g.kv_cache_specs.items():
            width = s.state_content_size_bytes
            want = None
            if name.endswith(".swa_cache"):
                want, logical = 528, 32
            elif name.endswith(".attn"):
                want, logical = (288 if mode == "fp4" else 528), 64
            elif name.endswith(".indexer.k_cache"):
                want, logical = 132, 64
            if want and (s.block_size != logical or g.block_size != logical):
                raise ValueError(f"KV21 {name}: expected logical block {logical}")
            if want and (width != want or str(s.dtype) != "torch.uint8"):
                raise ValueError(
                    f"KV21 {name}: expected uint8/{want}, got {s.dtype}/{width}"
                )
            layers.append(
                (
                    name,
                    type(s).__name__,
                    str(s.dtype),
                    s.num_heads,
                    str(s.tokens_per_state),
                    s.block_size,
                    width,
                    s.page_size_bytes,
                    str(getattr(s, "cache_dtype_str", None)),
                )
            )
        rows.append(
            (
                g.manager_cls.__name__,
                g.block_size,
                layers if ordered else sorted(layers),
            )
        )
    for suffix in (".attn", ".indexer.k_cache"):
        states = sorted(
            s.num_states
            for g in groups
            for name, s in g.kv_cache_specs.items()
            if name.endswith(suffix)
        )
        if states != [32, 32, 32, 64]:
            raise ValueError(f"KV21 {suffix} expected 3x32+64 states, got {states}")
    return rows if ordered else sorted(rows)


def store_prefix(worker, prefix):
    mode = check_mode(prefix if prefix.startswith(ROOT) else None)
    if not mode:
        return prefix
    if prefix not in ("ds1214lab17", tag(mode)):
        raise ValueError(f"Unexpected lab17 Mooncake cache_prefix: {prefix!r}")
    layout = schema(worker._kv_cache_groups, mode, ordered=True)
    # No DP rank, pool capacity, request/run ID, or process address.
    key = digest([layout, worker.block_size, worker.hash_block_size])
    return f"{tag(mode)}-{key[:32]}"


def handshake(worker, caches, original, logger):
    mode = check_mode(
        worker.kv_transfer_config.get_from_extra_config("ds_kv21_abi", None)
    )
    if not mode:
        return original
    if worker._TRANSFER_MODE != "push" or worker.use_host_buffer:
        raise ValueError("KV21 requires NIXL push with direct device buffers")
    worker.enforce_compat_hash = True  # also overrides legacy launch argv
    config = worker.kv_cache_config
    groups = schema(config.transfer_groups, mode, ordered=False)
    views = []
    for name, spec in sorted(worker._layer_specs.items()):
        t = caches[name]
        region = worker._region_by_layer[name]
        length = worker.block_len_per_layer[region]
        pitch = worker.block_stride_per_layer[region]
        split = worker._physical_blocks_per_group[
            config.transfer_group_index_by_layer[name]
        ]
        size = t.element_size()
        width = spec.state_content_size_bytes
        shape = tuple(t.shape[1:])
        strides = tuple(v * size for v in t.stride()[1:])
        storage = t.untyped_storage()
        end = t.data_ptr() - storage.data_ptr() + (t.shape[0] - 1) * pitch + length
        if os.getenv("DS1214_KV_COMPACT") == "1":
            # TP1 BLHNC: 3 x 32 + 64 history and index states, or four SWA pages.
            if mode != "fp4" or pitch != 67584 or split != 1:
                raise ValueError(f"KV21 compact {name}: {mode=} {pitch=} {split=}")
            if name.endswith(".indexer.k_cache"):
                if length != {32: 4352, 64: 8448}[spec.num_states]:
                    raise ValueError(f"KV21 compact {name}: bad index page {length}")
        if (
            shape != (1, spec.num_states // split, width // size)
            or width % size
            or spec.num_states % split
            or str(t.dtype) != str(spec.dtype)
            or strides[1:] != (width, size)
            or t.shape[0] != worker.region_num_blocks[region]
            or pitch != t.stride(0) * size
            or pitch < length
            or length * split != spec.page_size_bytes
            or end > storage.nbytes()
        ):
            raise ValueError(
                f"KV21 bad view {name}: {t.shape=} {strides=} {length=} {pitch=} {end=}"
            )
        # P and D own their own pitches and offsets. Only inner strides of
        # non-singleton dimensions affect the meaning of the copied bytes.
        views.append((name, split, length, shape, strides[1:]))
    if not all(
        any(v[0].endswith(suffix) for v in views)
        for suffix in (".attn", ".swa_cache", ".indexer.k_cache")
    ):
        raise ValueError("KV21 missing main/SWA/indexer transfer views")
    layout = digest([worker.transfer_kv_cache_layout, groups, views])
    result = digest([original, tag(mode), layout])
    logger.info(
        "KV21 NIXL abi=%s native=%s layout=%s hash=%s views=%d pitches=%s",
        tag(mode),
        original,
        layout,
        result,
        len(views),
        sorted(set(worker.block_stride_per_layer)),
    )
    return result
