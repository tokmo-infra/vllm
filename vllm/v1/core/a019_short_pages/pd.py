# SPDX-License-Identifier: Apache-2.0
"""Rank-local Mooncake exact descriptors for short FP8 draft pages."""
from hashlib import sha256
from math import isfinite

from .binding import ABI, HISTORY, PAGE, PMU, TOKEN_BYTES, Part, ceildiv, pd_spans
from .binding import unpack_binding


def part_from_views(gid, names, caches, owners, rows):
    names = tuple(sorted(names))
    part = None
    schema = []
    for i, name in enumerate(names):
        t, owner = caches[name], owners[name]
        s = t.untyped_storage()
        p = Part(gid, names, s.data_ptr(), s.nbytes(), rows)
        scales = (owner._k_scale_float, owner._v_scale_float)
        if (
            (part is not None and p != part) or not t.is_cuda
            or str(t.dtype) != 'torch.uint8' or tuple(t.shape) != (rows, 8, PAGE, 256)
            or t.stride() != (p.stride, 256, TOKEN_BYTES, 1)
            or t.data_ptr() != p.base_addr + i * PAGE * TOKEN_BYTES
            or owner.kv_cache_dtype != 'fp8_e4m3'
            or owner.get_attn_backend().get_name() != 'TRITON_ATTN'
            or not all(isfinite(x) and x > 0 for x in scales)
        ):
            raise ValueError(f'Invalid physical short FP8 slab: {name}')
        part = p
        schema.append((name, scales))
    schema = (ABI, gid, PMU, PAGE, HISTORY, TOKEN_BYTES, tuple(schema))
    return part, sha256(repr(schema).encode()).hexdigest()


def group_parts(cache, views, owners):
    rows = cache.draft_short_rows or {}
    if not rows:
        return {}, {}
    if (sorted(len(cache.kv_cache_groups[g].layer_names) for g in rows) != [2, 3]
            or cache.transfer_group_ids != tuple(range(len(cache.kv_cache_groups)))):
        raise ValueError('A019 short page requires identity transfer group ordering')
    parts, abi = {}, {}
    for gid, n in rows.items():
        parts[gid], abi[gid] = part_from_views(
            gid, cache.kv_cache_groups[gid].layer_names, views, owners, n)
    return parts, abi


def tail_bindings(runtime, gid, ids, cutoff, *, receive=False):
    col = ceildiv(cutoff, PMU) - len(ids)
    if col < 0:
        raise ValueError('PD logical tail does not match the cutoff')
    return list(runtime.describe(gid, ids, receive=receive, first_col=col).values())


def _checked_snapshots(raw, tail, cutoff, *, exclusive):
    if len(raw) > len(tail):
        raise ValueError('Too many short bindings for advertised PD tail')
    first = ceildiv(cutoff, PMU) - len(tail)
    if first < 0:
        raise ValueError('Bad short PD tail coordinates')
    binds = [unpack_binding(w) for w in raw]
    if any(b.col < first or b.col >= first + len(tail)
           or b.logical_id != tail[b.col - first] for b in binds):
        raise ValueError('Short descriptor is not bound to advertised columns')
    if exclusive and {b.logical_id for b in binds} != {i for i in tail if i}:
        raise ValueError('Missing exclusive short PD destination')
    return binds


def exact_spans(cutoff, p_tail, d_tail, p_raw, d_raw, d_loaded, p_part, d_part):
    if not cutoff or len(d_tail) > 2 or len(p_tail) > 2:
        raise ValueError('Invalid A019 short PD endpoint or logical tail')
    sources = _checked_snapshots(p_raw, p_tail, cutoff, exclusive=False)
    destinations = _checked_snapshots(d_raw, d_tail, cutoff, exclusive=True)
    loaded = [unpack_binding(w) for w in d_loaded]
    for b in loaded:
        if any(t is not None and t.writable for t in b.tiles):
            raise ValueError('Local PD cache hit must be readonly')
    return pd_spans(cutoff, sources, destinations, p_part, d_part, loaded=loaded)
