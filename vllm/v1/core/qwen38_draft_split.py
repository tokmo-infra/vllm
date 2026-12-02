"""Opt-in typed draft SWA packing for the Qwen CUDA V2 Mooncake stack."""

import hashlib
import json
import math
import os
from dataclasses import dataclass, replace

from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)

FLAG = "QWEN38_DRAFT_SWA_SPLIT"
NAMESPACE = "draft-swa-split-v1"


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


def valid_block_ids(groups, rows):
    if rows <= 1:
        return False
    owners = {}
    for gid, blocks in enumerate(groups):
        for block in blocks:
            if block == 0:
                continue
            if not 0 < block < rows or owners.setdefault(block, gid) != gid:
                return False
    return True


def _validate_config(config):
    pc, cc = config.parallel_config, config.cache_config
    spec = config.speculative_config
    role = os.environ.get("VLLM_QWEN38_PD_ROLE")
    kv = config.kv_transfer_config
    children = [] if kv is None else kv.kv_connector_extra_config.get("connectors", [])
    connectors = {item.get("kv_connector"): item for item in children}
    pd = connectors.get("MooncakeConnector", {})
    store = connectors.get("MooncakeStoreConnector", {})
    prefix = store.get("kv_connector_extra_config", {}).get("cache_prefix", "")
    topology = (
        pc.tensor_parallel_size, pc.pipeline_parallel_size,
        pc.prefill_context_parallel_size, pc.decode_context_parallel_size,
    )
    if topology != (1, 1, 1, 1):
        raise ValueError(
            "Draft SWA split requires CUDA rank-local topology: "
            f"(TP, PP, PCP, DCP)={topology!r}; expected (1, 1, 1, 1)"
        )
    if not (
        config.qwen38_dflash2 and current_platform.is_cuda()
        and config.use_v2_model_runner and spec.kv_cache_dtype == "fp8_e4m3"
        and getattr(spec.attention_backend, "name", None) == "TRITON_ATTN"
        and not pc.enable_eplb
        and not config.scheduler_config.disable_hybrid_kv_cache_manager
        and config.attention_config.hisparse_config is None
        and cc.block_size == cc.prefix_match_unit and cc.enable_prefix_caching
        and cc.cache_dtype == "nvfp4"
        and cc.get_resolved_kv_cache_layout().name == "BLNHC"
        and cc.num_gpu_blocks_override is None and cc.kv_cache_memory_bytes is None
        and role in {"prefill", "decode"} and kv is not None
        and (role == "prefill") == config.qwen38_p_dflash2_context_only
        and kv.kv_connector == "MultiConnector" and len(children) == 2
        and not kv.kv_connector_module_path
        and pd.get("kv_role") == ("kv_producer" if role == "prefill" else "kv_consumer")
        and store.get("kv_role") == ("kv_both" if role == "prefill" else "kv_consumer")
        and pd.get("kv_connector_extra_config", {}).get("mooncake_protocol") == "rdma"
        and isinstance(prefix, str) and NAMESPACE in prefix.split("/")
        and (not gdn_pack_enabled() or GDN_NAMESPACE in prefix.split("/"))
        and not any(child.get("kv_connector_module_path") for child in children)
        and os.environ.get("QWEN38_DRAFT_SWA_EXACT_WIRE") == "1"
    ):
        raise ValueError(
            "Draft SWA split requires CUDA V2, BLNHC, rank-local PD/Store, "
            "and an isolated namespace"
        )


def _specs(group):
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return {name: spec.kv_cache_specs[name] for name in group.layer_names}
    return dict.fromkeys(group.layer_names, spec)


def _draft(spec):
    return type(spec) is SlidingWindowSpec and spec.is_draft


def draft_groups(groups):
    result = {}
    for gid, group in enumerate(groups):
        specs = _specs(group)
        if not any(spec.is_draft for spec in specs.values()):
            continue
        if not all(_draft(spec) for spec in specs.values()):
            raise ValueError("Draft SWA split requires pure draft groups")
        result[gid] = specs
    return result


def _make_group(group, specs):
    spec = UniformTypeKVCacheSpecs.from_specs(specs)
    if spec is None:
        raise ValueError("Draft SWA group is not uniform")
    return replace(group, layer_names=list(specs), kv_cache_spec=spec)


def smallest_split(specs, row_limit):
    """Exact minimum groups, with stable tie breaking and bounded startup work."""
    if not 2 <= len(specs) <= 12 or row_limit <= 0:
        raise ValueError("Draft SWA split supports two to twelve draft layers")
    widths = {name: spec.page_size_bytes for name, spec in specs.items()}
    if not all(0 < width <= row_limit for width in widths.values()):
        raise ValueError("One draft layer is larger than the aligned non-draft row")
    order = sorted(specs, key=lambda name: -widths[name])
    lower = (sum(widths.values()) + row_limit - 1) // row_limit
    for count in range(lower, len(order) + 1):
        bins = [[] for _ in range(count)]
        free = [row_limit] * count

        def place(index):
            if index == len(order):
                return True
            name, seen = order[index], set()
            width = widths[name]
            for b in sorted(range(count), key=free.__getitem__, reverse=True):
                remaining = free[b]
                if remaining < width or remaining in seen:
                    continue
                seen.add(remaining)
                bins[b].append(name)
                free[b] -= width
                if place(index + 1):
                    return True
                free[b] += width
                bins[b].pop()
            return False

        if place(0):
            rank = {name: i for i, name in enumerate(specs)}
            ordered = [tuple(sorted(part, key=rank.__getitem__)) for part in bins]
            return tuple(sorted(ordered, key=lambda part: rank[part[0]]))
    raise AssertionError("No bin packing found despite valid individual widths")


def _require_abi(ok, field, value, expected, scope="config"):
    if not ok:
        raise ValueError(
            f"Unsupported draft SWA ABI ({scope}): {field}={value!r}; "
            f"expected {expected}"
        )


def _validate_draft_abi(config, groups, gid, specs):
    pmu = config.cache_config.prefix_match_unit
    _require_abi(pmu and pmu > 0 and pmu % 16 == 0, "prefix_match_unit", pmu,
                 "a positive multiple of 16")
    hash_lookahead = config.num_hash_lookahead_tokens
    _require_abi(hash_lookahead == 0, "num_hash_lookahead_tokens", hash_lookahead,
                 "0 for the exact-wire checkpoint interval")
    prefill_lookahead = config.num_prefill_lookahead_tokens
    retained = max(0, prefill_lookahead - 1)
    for idx, group in enumerate(groups):
        scope = f"group {idx}"
        _require_abi(not group.host_resident, "host_resident", group.host_resident,
                     "False", scope)
        _require_abi(group.enable_kv_transfer, "enable_kv_transfer",
                     group.enable_kv_transfer, "True", scope)
        replay = group.kv_cache_spec.prefix_replay_tokens
        _require_abi(replay == 0, "prefix_replay_tokens", replay, "0", scope)
    eagle = groups[gid].is_eagle_group
    _require_abi(not eagle, "is_eagle_group", eagle, "False", f"group {gid}")
    windows = sorted({s.sliding_window for s in specs.values()})
    _require_abi(len(windows) == 1 and 2 <= windows[0] <= pmu,
                 "sliding_windows", windows, f"one value in [2, {pmu}]", f"group {gid}")
    # The flag is a sharding policy, not a world size. _validate_config has
    # already required PCP=DCP=1; preserve the flag rather than reclassifying it.
    for name, s in specs.items():
        _require_abi(s.prefix_cacheable, "prefix_cacheable", s.prefix_cacheable,
                     "True", name)
        extra = s.extra_retained_tokens
        _require_abi(extra == retained, "extra_retained_tokens", extra,
                     f"{retained} from prefill lookahead {prefill_lookahead}", name)
        # A013 certifies only the unextended SWA interval; never truncate it.
        _require_abi(extra == 0, "extra_retained_tokens", extra,
                     f"0 for exact wire (prefill lookahead={prefill_lookahead})", name)
        _require_abi(s.block_size == pmu, "block_size", s.block_size, str(pmu), name)
        shape = s.num_kv_heads, s.head_size, s.head_size_v
        _require_abi(shape[0] > 0 and shape[1] > 0 and shape[1] == shape[2],
                     "(num_kv_heads, head_size, head_size_v)", shape,
                     "positive head count and equal positive K/V dimensions", name)
        _require_abi(s.kv_quant_mode is KVQuantMode.FP8_PER_TENSOR, "kv_quant_mode",
                     s.kv_quant_mode, "FP8_PER_TENSOR", name)
        width = pmu * shape[0] * 2 * shape[1]
        _require_abi(s.page_size_bytes == width, "page_size_bytes", s.page_size_bytes,
                     str(width), name)


def split_groups(config, groups, physical_row):
    _validate_config(config)
    selected = draft_groups(groups)
    if len(selected) != 1 or not any(
        isinstance(spec, MambaSpec)
        for group in groups for spec in iter_layer_specs(group.kv_cache_spec)
    ):
        raise ValueError("Expected one pure draft SWA group and recurrent groups")
    (gid, specs), = selected.items()
    draft = groups[gid]
    _validate_draft_abi(config, groups, gid, specs)
    baseline = physical_row(groups)
    others = groups[:gid] + groups[gid + 1:]
    # Include original draft stride alignment when determining the floor.
    singles = [_make_group(draft, {name: spec}) for name, spec in specs.items()]
    floor = physical_row(others + singles)
    if floor >= baseline:
        raise ValueError("Draft SWA does not widen the shared allocation")
    parts = smallest_split(specs, floor)
    out = list(groups)
    out[gid] = _make_group(draft, {name: specs[name] for name in parts[0]})
    out.extend(_make_group(draft, {name: specs[name] for name in part}) for part in parts[1:])
    if physical_row(out) != floor:
        raise ValueError("Draft SWA split disagrees with the physical row calculation")
    return out


def cap_profiled_memory(available, groups, physical_row):
    selected = draft_groups(groups)
    if len(selected) < 2:
        raise ValueError("Draft SWA split configuration is missing split draft groups")
    first = next(iter(selected))
    merged = {name: spec for specs in selected.values() for name, spec in specs.items()}
    baseline_groups = [g for i, g in enumerate(groups) if i not in selected]
    baseline_groups.append(_make_group(groups[first], merged))
    original, packed = physical_row(baseline_groups), physical_row(groups)
    if not 0 < packed < original:
        raise ValueError("Draft SWA split has no reservation saving")
    return [(n // original) * packed for n in available]


@dataclass(frozen=True)
class DraftRegion:
    name: str
    group: int
    base: int
    stride: int
    size: int


@dataclass(frozen=True)
class DraftRegistration:
    regions: tuple[DraftRegion, ...]
    layer_spans: dict[str, tuple[int, int, int]]
    fingerprint: str


def registration(groups, caches, owners, rows, block_factor=1):
    if not enabled():
        return None
    selected = draft_groups(groups)
    if len(selected) < 2 or block_factor != 1 or rows <= 1:
        raise ValueError("Draft SWA split needs distinct groups and unsplit pages")
    shared = None
    schema, regions, spans = [], [], {}
    for gid, specs in selected.items():
        entries = []
        for name, spec in specs.items():
            cache, owner = caches[name], owners[name]
            storage = cache.untyped_storage()
            base = storage.data_ptr()
            stride = cache.stride(0)
            heads, dim, page = spec.num_kv_heads, spec.head_size, spec.block_size
            size = spec.page_size_bytes
            scale = (owner._k_scale_float, owner._v_scale_float)
            offset = cache.data_ptr() - base
            if shared is None:
                shared = (base, stride)
            if not (
                tuple(cache.shape) == (rows, heads, page, 2 * dim)
                and tuple(cache.stride()) == (stride, 2 * dim, heads * 2 * dim, 1)
                and str(cache.dtype) == "torch.uint8" and cache.element_size() == 1
                and storage.nbytes() == rows * stride and shared == (base, stride)
                and 0 <= offset <= stride - size
                and owner.kv_cache_dtype == "fp8_e4m3"
                and owner.get_attn_backend().get_name() == "TRITON_ATTN"
                and all(math.isfinite(x) and x > 0 for x in scale)
            ):
                raise ValueError(f"Unsupported draft SWA split view: {name}")
            entries.append((offset, name, size, heads, dim, page, spec.sliding_window,
                            tuple(float(x).hex() for x in scale)))
            spans[name] = (cache.data_ptr(), stride, size)
        entries.sort()
        end = 0
        for offset, name, size, *_ in entries:
            if offset != end:
                raise ValueError(f"Noncontiguous split draft group span: {name}")
            end += size
        regions.append(DraftRegion(entries[0][1], gid, base, stride, end))
        schema.append((gid, stride, entries))
    serial = json.dumps((NAMESPACE, schema), separators=(",", ":"))
    if gdn_pack_enabled():
        pmu = next(iter(next(iter(selected.values())).values())).block_size
        recurrent = _gdn_schema(groups, caches, owners, rows, shared, pmu)
        if recurrent is not None:
            serial = json.dumps((serial, recurrent), separators=(",", ":"))
    digest = hashlib.sha256(serial.encode()).hexdigest()
    return DraftRegistration(tuple(regions), spans, digest)

GDN_FLAG = "QWEN38_GDN_ROW_PACK"
GDN_NAMESPACE = "gdn-row-pack-v1"


def gdn_pack_enabled():
    value = os.environ.get(GDN_FLAG, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{GDN_FLAG} must be 0 or 1")
    return value == "1"


def _is_gdn(spec):
    return (
        type(spec) is MambaSpec
        and getattr(spec.mamba_type, "name", "") == "GDN_ATTN"
    )


def _gdn_groups(groups):
    return {
        gid: specs
        for gid, group in enumerate(groups)
        if (specs := _specs(group)) and all(map(_is_gdn, specs.values()))
    }


def _eligible_gdn(groups, pmu):
    selected = _gdn_groups(groups)
    if not selected:
        return selected, {}, "no pure typed GDN groups"
    role = groups[next(iter(selected))].role
    for gid, group in enumerate(groups):
        contains_gdn = any(map(_is_gdn, _specs(group).values()))
        if contains_gdn and (
            gid not in selected
            or type(group.kv_cache_spec) is not UniformTypeKVCacheSpecs
            or group.is_eagle_group or group.host_resident
            or not group.enable_kv_transfer or group.role != role
        ):
            return selected, {}, f"GDN group {gid} has mixed specs or ownership"

    specs = {name: spec for group in selected.values() for name, spec in group.items()}
    spec = next(iter(specs.values()))
    if not (
        spec.mamba_cache_mode == "align" and spec.block_size == pmu
        and spec.page_size_bytes > 0 and spec.page_size_bytes == spec.state_content_size_bytes
        and all(s == spec and not s.is_draft for s in specs.values())
    ):
        return selected, specs, "requires identical unpadded align-mode states at the PMU"
    return selected, specs, None


def pack_gdn_groups(config, groups, physical_row, logger):
    """Use the fewest balanced GDN groups that fit the other groups' row."""
    def skip(reason):
        logger.info("QWEN38_GDN_ROW_PACK skipped: %s", reason)
        return groups

    cc = config.cache_config
    if cc.mamba_cache_mode != "align":
        return skip("requires mamba_cache_mode=align")
    selected, specs, reason = _eligible_gdn(groups, cc.prefix_match_unit)
    if reason is not None:
        return skip(reason)
    name, spec = next(iter(specs.items()))
    gids = list(selected)
    template = groups[gids[0]]
    old_stride = physical_row(groups)
    other = [group for gid, group in enumerate(groups) if gid not in selected]
    if not other:
        return skip("no other groups to set the row-width floor")
    floor = physical_row(other + [_make_group(template, {name: spec})])
    if floor >= old_stride:
        return skip(f"other groups or alignment already set the row width ({floor} bytes)")
    per_row = floor // spec.page_size_bytes
    n = (len(specs) + per_row - 1) // per_row
    if n < len(gids):
        return skip("packing would remove existing group IDs")

    # Stable order across P/D; keep every other group's ID (including draft).
    names = sorted(specs)
    out = list(groups)
    for i in range(n):
        part = _make_group(template, {name: specs[name] for name in names[i::n]})
        if i < len(gids):
            out[gids[i]] = part
        else:
            out.append(part)
    # Preserve the denominator used by A019 to cap profiled row counts.
    drafts = draft_groups(groups)
    if len(drafts) < 2:
        return skip("expected the existing A019 typed draft split")
    merged_draft = {name: s for part in drafts.values() for name, s in part.items()}
    merged = _make_group(groups[next(iter(drafts))], merged_draft)

    def unsplit(candidate):
        return physical_row([g for i, g in enumerate(candidate) if i not in drafts] + [merged])

    if physical_row(out) != floor or unsplit(out) != unsplit(groups):
        return skip("would miss the aligned floor or change the draft row budget")
    logger.info(
        "QWEN38_GDN_ROW_PACK applied: groups=%s -> %s, stride=%d -> %d",
        [len(part) for part in selected.values()],
        [len(names[i::n]) for i in range(n)], old_stride, floor,
    )
    return out


def _gdn_schema(groups, caches, owners, rows, shared, pmu):
    """Certify GDN layer identity and actual page views for Peer and Store."""
    selected, _, reason = _eligible_gdn(groups, pmu)
    if reason is not None:
        return None  # Unsupported typed structures use the unchanged A019 ABI.
    base, stride = shared
    schema = []
    for gid, specs in selected.items():
        entries = []
        for name, spec in specs.items():
            cache = caches[name]
            size = spec.page_size_bytes
            storage = cache.untyped_storage()
            offset = cache.data_ptr() - base
            owner = owners[name]
            if not (
                type(owner).__name__ == "QwenGatedDeltaNetAttention"
                and storage.data_ptr() == base and storage.nbytes() == rows * stride
                and tuple(cache.shape) == (rows, 1, 1, size)
                and tuple(cache.stride()) == (stride, size, size, 1)
                and str(cache.dtype) == "torch.int8" and cache.element_size() == 1
                and 0 <= offset <= stride - size
                and tuple(owner.get_state_shape()) == spec.shapes
                and tuple(owner.get_state_dtype()) == spec.dtypes
            ):
                raise ValueError(f"Unsupported GDN packing view: {name}")
            entries.append((offset, name, size, spec.block_size, spec.shapes,
                            tuple(map(str, spec.dtypes))))
        entries.sort()
        end = 0
        for offset, name, size, *_ in entries:
            if offset != end:
                raise ValueError(f"Invalid GDN packing span: {name}")
            end += size
        schema.append((gid, entries))
    return GDN_NAMESPACE, stride, schema
