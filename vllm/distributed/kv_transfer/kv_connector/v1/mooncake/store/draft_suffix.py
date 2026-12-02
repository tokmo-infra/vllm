"""A019 rank-local Mooncake Store descriptors for aligned DFlash checkpoints."""

from dataclasses import dataclass
from math import isfinite

import torch

from .layout import RankLocalStoreLayout

FLAG = "QWEN38_DRAFT_STORE_SUFFIX"
SCHEMA = "draft-store-suffix-v1"
PAGE = 3200
WINDOW = 2048
HEAD_ROWS = PAGE - WINDOW + 1
TOKEN_BYTES = 2048


def validate_config(
    worker, config, kv_cache_config, extra, role, exact_wire, *,
    schema=SCHEMA, logical_size=PAGE, hash_size=PAGE,
):
    """Gate before opening Mooncake or starting any transfer threads."""
    # A019 _validate_qwen38_dflash2 checks the dedicated P2P role on the
    # parent config. MultiConnector replaces kv_transfer_config in each copy;
    # qwen38_p_dflash2_context_only is therefore false on both Store children.
    store_role = {"prefill": "kv_both", "decode": "kv_consumer"}.get(role)
    cache = config.cache_config
    if not (0 < hash_size <= logical_size and logical_size % hash_size == 0):
        raise ValueError(f"{schema}: prefix hash unit must divide the logical checkpoint")
    match_unit = cache.prefix_match_unit
    if schema != SCHEMA and match_unit is None:
        match_unit = hash_size  # Native resolver already validated the GCD fallback.
    topology = (worker.tp_size, worker.pp_size, worker.pcp_size, worker.dcp_size)
    checks = (
        ("TP/PP/PCP/DCP", topology, (1, 1, 1, 1)),
        ("HMA", worker._is_hma_required, True),
        ("load_async", worker.load_async, True),
        ("capacity_only", worker._capacity_only, False),
        ("save_decode_cache", worker.save_decode_cache, False),
        ("qwen38_dflash2", config.qwen38_dflash2, True),
        ("use_v2_model_runner", config.use_v2_model_runner, True),
        ("prefix_match_unit", match_unit, hash_size),
        ("enable_prefix_caching", cache.enable_prefix_caching, True),
        ("resolved_cache_layout", cache.get_resolved_kv_cache_layout().name, "BLNHC"),
        ("block_size", worker.block_size, logical_size),
        ("hash_block_size", worker.hash_block_size, hash_size),
        ("kv_cache_layout", kv_cache_config.kv_cache_layout, "BLNHC"),
        (
            "cache_hit_alignment_tokens",
            kv_cache_config.cache_hit_alignment_tokens,
            logical_size,
        ) if schema == SCHEMA else (
            "cache_hit_alignment_divides_checkpoint",
            kv_cache_config.cache_hit_alignment_tokens is None or (
                0 < kv_cache_config.cache_hit_alignment_tokens <= logical_size
                and logical_size % kv_cache_config.cache_hit_alignment_tokens == 0
            ),
            True,
        ),
        ("has_mamba_layers", kv_cache_config.has_mamba_layers, True),
        ("hisparse_host_num_blocks", kv_cache_config.hisparse_host_num_blocks, None),
        ("num_prefill_lookahead_tokens", config.num_prefill_lookahead_tokens, 1),
        ("num_hash_lookahead_tokens", config.num_hash_lookahead_tokens, 0),
        ("exact_wire", exact_wire, True),
        (
            "Store child connector",
            config.kv_transfer_config.kv_connector,
            "MooncakeStoreConnector",
        ),
        ("Store child kv_role", worker.kv_role, store_role),
        (
            "cache_prefix schema segment",
            schema in str(extra.get("cache_prefix", "")).split("/"),
            True,
        ),
    )
    failures = [
        f"{name}={actual!r} (expected {expected!r})"
        for name, actual, expected in checks
        if actual != expected
    ]
    if store_role is None:
        failures.insert(
            0, f"VLLM_QWEN38_PD_ROLE={role!r} (expected prefill or decode)"
        )
    if failures:
        raise ValueError(
            f"{schema} requires the A019 aligned rank-local P/D ABI: "
            + "; ".join(failures)
        )


@dataclass(frozen=True)
class Layer:
    storage: int
    storage_size: int
    base: int
    stride: int
    rows: int

    def suffix(self):
        offset = self.base - self.storage
        if not (
            self.storage > 0
            and self.rows > 1
            and self.stride >= PAGE * TOKEN_BYTES
            and 0 <= offset <= self.stride - PAGE * TOKEN_BYTES
            and self.storage_size == self.rows * self.stride
            and self.base + (self.rows - 1) * self.stride + PAGE * TOKEN_BYTES
            <= self.storage + self.storage_size
        ):
            raise ValueError(f"{SCHEMA}: out-of-bounds registered draft page")
        return (
            self.base + HEAD_ROWS * TOKEN_BYTES,
            self.stride,
            (PAGE - HEAD_ROWS) * TOKEN_BYTES,
        )


def layer_region(group, spec, view, span, rows, owner, sliding_window_type):
    """Check the actual tensor view and the existing typed split registration."""
    if not (
        type(spec) is sliding_window_type
        and spec.block_size == PAGE
        and spec.sliding_window == WINDOW
        and spec.prefix_cacheable
        and spec.extra_retained_tokens == spec.prefix_replay_tokens == 0
        and int(spec.kv_quant_mode) == 1
        and not group.host_resident
        and not group.is_eagle_group
        and group.enable_kv_transfer
        and view.is_cuda
        and view.dtype == torch.uint8
        and view.element_size() == 1
        and tuple(view.shape) == (rows, 8, PAGE, 256)
        and tuple(view.stride()[1:]) == (256, TOKEN_BYTES, 1)
        and owner.kv_cache_dtype == "fp8_e4m3"
        and owner.get_attn_backend().get_name() == "TRITON_ATTN"
        and all(
            isfinite(s) and s > 0 for s in (owner._k_scale_float, owner._v_scale_float)
        )
    ):
        raise ValueError(f"{SCHEMA}: unsupported draft SWA checkpoint view")
    storage = view.untyped_storage()
    actual = (view.data_ptr(), view.stride(0), PAGE * TOKEN_BYTES)
    if actual != span:
        raise ValueError(f"{SCHEMA}: inconsistent exact registration")
    layer = Layer(storage.data_ptr(), storage.nbytes(), actual[0], actual[1], rows)
    expected = layer.suffix()
    return expected, view[:, :, :HEAD_ROWS, :]


class DraftSuffixLayout(RankLocalStoreLayout):
    """Short value with the original 3200-token key and logical descriptor extent."""

    def __init__(self, metadata, hash_size, rows, spans, heads):
        super().__init__(metadata, PAGE, hash_size)
        if hash_size != PAGE or len(spans) != len(heads) or not spans:
            raise ValueError(f"{SCHEMA}: invalid Store draft descriptor")
        self._rows = rows
        self.heads = tuple(heads)
        self.register_page_regions(spans)

    def prepare_values(self, chunks, block_ids, shard_ids):
        if len(chunks) != len(shard_ids):
            raise ValueError(f"{SCHEMA}: unpaired descriptors")
        bids = []
        for (start, end), shard in zip(chunks, shard_ids, strict=True):
            col = start // PAGE
            if (
                shard != 0
                or start < 0
                or start % PAGE
                or end - start != PAGE
                or not 0 <= col < len(block_ids)
                or not 0 < block_ids[col] < self._rows
            ):
                raise ValueError(f"{SCHEMA}: invalid logical checkpoint or block ID")
            bids.append(block_ids[col])
        if len(set(bids)) != len(bids):
            raise ValueError(f"{SCHEMA}: duplicate block IDs")
        return super().prepare_values(chunks, block_ids, shard_ids)


def validate_load(layout, chunks, token_len, boundary):
    """The only needed draft page ends exactly at the agreed full-group hit."""
    if isinstance(layout, DraftSuffixLayout) and (
        token_len <= 0
        or token_len % PAGE
        or (boundary is not None and boundary != token_len)
        or chunks != [(token_len - PAGE, token_len)]
    ):
        raise ValueError(f"{SCHEMA}: load does not cover the aligned draft window")


def clear_heads(jobs, stream=None):
    """Zero only omitted rows, at most one wait on the receive thread per request."""
    if not jobs:
        return stream
    device = jobs[0][0].heads[0].device
    if any(view.device != device for layout, _ in jobs for view in layout.heads):
        raise ValueError(f"{SCHEMA}: draft cache destinations span devices")
    with torch.inference_mode(), torch.cuda.device(device):
        if stream is None:
            stream = torch.cuda.Stream(device=device)
        try:
            with torch.cuda.stream(stream):
                for layout, blocks in jobs:
                    for block in blocks:
                        for view in layout.heads:
                            view[block].zero_()
        finally:
            # Do not publish or free destinations while a head write is pending,
            # even if a later group fails. Never synchronize the model stream.
            stream.synchronize()
    return stream


def enabled(env):
    value = env.get(FLAG, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{FLAG} must be 0 or 1")
    return value == "1"


def validate_destinations(draft, block_ids_by_group):
    if len(draft) != 2 or len({block for _, block in draft}) != 2:
        raise ValueError(f"{SCHEMA}: two unique draft destinations required")
    for group, block in draft:
        if block_ids_by_group[group].count(block) != 1 or any(
            block in ids for gid, ids in enumerate(block_ids_by_group) if gid != group
        ):
            raise ValueError(f"{SCHEMA}: draft destination overlaps another page")
