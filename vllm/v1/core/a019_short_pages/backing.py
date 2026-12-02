"""Split rank-local draft backing while leaving scheduler hash geometry intact."""
from dataclasses import replace

from vllm.v1.core.qwen38_draft_split import draft_groups
from vllm.v1.kv_cache_interface import KVCacheTensor, UniformTypeKVCacheSpecs

TILE = 128


def project(spec, tile):
    if spec.block_size % tile or spec.page_size_padded is not None:
        raise ValueError('Short tiles need divisible unpacked draft pages')
    small = replace(spec, block_size=tile)
    if small.page_size_bytes * spec.block_size != spec.page_size_bytes * tile:
        raise ValueError('FP8 tile has a different per-token representation')
    return small


def quotas(config, vcfg, tile=TILE):
    """Reserve native per-request active bound; account for null in each pool."""
    groups = draft_groups(config.kv_cache_groups)
    if not groups:
        raise ValueError('Expected draft sliding-window groups')
    sc = vcfg.scheduler_config
    rows = {}
    slab_bytes = 0
    for gid, specs in groups.items():
        small = [project(s, tile) for s in specs.values()]
        per_req = max(s.max_admission_blocks_per_request(
            vcfg.max_in_flight_tokens + vcfg.num_lookahead_tokens,
            vcfg.model_config.max_model_len,
        ) for s in small)
        rows[gid] = 1 + sc.max_num_seqs * per_req
        slab_bytes += rows[gid] * sum(s.page_size_bytes for s in small)
    original = {t.size for t in config.kv_cache_tensors}
    if len(original) != 1:
        raise ValueError('Expected one native shared backing')
    budget = original.pop()
    stride, rem = divmod(budget, config.num_blocks)
    if rem or any(t.block_stride != stride for t in config.kv_cache_tensors):
        raise ValueError('Expected native block-outer shared backing')
    count = (budget - slab_bytes) // stride
    minimum = 1
    for gid, group in enumerate(config.kv_cache_groups):
        if gid not in rows:
            s = group.kv_cache_spec
            if isinstance(s, UniformTypeKVCacheSpecs):
                minimum += s.max_memory_usage_pages(vcfg)
            else:
                size = s.max_memory_usage_bytes(vcfg)
                minimum += -(-size // s.page_size_bytes)
    if count < minimum:
        raise ValueError(f'Short pools leave {count} main rows; need {minimum}')
    return count, rows


def worker_config(logical, tile=TILE):
    """Project only the runner copy, using group IDs from the logical plan."""
    rows = logical.draft_short_rows
    specs = draft_groups(logical.kv_cache_groups)
    if rows.keys() != specs.keys():
        raise ValueError('Draft pool / group mismatch')
    groups = list(logical.kv_cache_groups)
    names = set().union(*(s.keys() for s in specs.values()))
    tensors = [t for t in logical.kv_cache_tensors if names.isdisjoint(t.layers)]
    for gid, layers in specs.items():
        small = {n: project(layers[n], tile) for n in sorted(layers)}
        group_spec = UniformTypeKVCacheSpecs.from_specs(small)
        widths = {s.page_size_bytes for s in small.values()}
        if group_spec is None or len(widths) != 1:
            raise ValueError('Expected uniform compact FP8 layers')
        pitch = widths.pop()
        groups[gid] = replace(groups[gid], kv_cache_spec=group_spec)
        stride = len(small) * pitch
        tensors.append(KVCacheTensor(rows[gid] * stride, list(small), pitch, stride))
    return replace(logical, kv_cache_groups=groups, kv_cache_tensors=tensors)


def allocate(config, device, layout, kernel_sizes, native):
    rows = config.draft_short_rows
    lookup = {n: g for g in rows for n in config.kv_cache_groups[g].layer_names}
    main = [t for t in config.kv_cache_tensors if t.layers[0] not in lookup]
    out = native(replace(config, draft_short_rows=None, kv_cache_tensors=main),
                 device, layout, kernel_sizes)
    for t in config.kv_cache_tensors:
        gid = lookup.get(t.layers[0])
        if gid is None:
            continue
        c = replace(config, draft_short_rows=None, num_blocks=rows[gid],
                    kv_cache_groups=[config.kv_cache_groups[gid]], kv_cache_tensors=[t])
        out.update(native(c, device, layout,
                          [kernel_sizes[gid]] if kernel_sizes is not None else None))
    return out


def worker_handles(config, views):
    import torch
    from .binding import Part

    parts, slabs = {}, {}
    for gid, rows in config.draft_short_rows.items():
        names = tuple(sorted(config.kv_cache_groups[gid].layer_names))
        t = views[names[0]]
        storage = t.untyped_storage()
        part = Part(gid, names, storage.data_ptr(), storage.nbytes(), rows)
        for i, name in enumerate(names):
            view = views[name]
            if (view.data_ptr() != part.base_addr + i * part.stride // len(names)
                    or view.stride(0) != part.stride or view.element_size() != 1):
                raise ValueError(f'Unexpected short backing for {name}')
        raw = torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage)
        parts[gid], slabs[gid] = part, raw.view(rows, part.stride)
    return parts, slabs
