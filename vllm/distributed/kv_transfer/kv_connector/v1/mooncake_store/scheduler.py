# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Scheduler-side logic for MooncakeStoreConnector."""

from collections.abc import Iterable, Sequence

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import get_max_offload_tokens
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.coordinator import (
    MooncakeStoreCoordinator,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    BoundaryPut,
    LoadSpec,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    ReqMeta,
    RequestTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import (
    is_mamba_group,
    is_mamba_prefix_caching_group,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from .retire_checkpoints import mark_prompt_retirement, retirement_enabled

logger = init_logger(__name__)


def _partial_tail_non_mamba_puts(
    coord: MooncakeStoreCoordinator,
    req_meta: ReqMeta,
    block_sizes: Sequence[int],
) -> list[BoundaryPut]:
    """Locate the non-Mamba blocks a partial-tail save publishes.

    A later request resumes at the prompt's Mamba checkpoint (`boundary`) only
    if both pieces of KV are stored:

    - Mamba groups: the state at `boundary`, handed off by the core as a
      boundary put of its own, so Mamba groups are not listed here.
    - Other groups: the KV from the last LCM-aligned normal save up to
      `boundary`. Each block is keyed by the hash at its end, clipped
      to the checkpoint boundary.

    Groups whose KV is not computed yet are omitted. For example, with LCM
    16, blocks of 4 tokens, and a checkpoint at 44, the full-attention blocks
    are 8-10, keyed at 36, 40 and 44.

    A Mamba state handed off at any other position, i.e. a shared-prefix
    junction (`--enable-mamba-shared-prefix-checkpoint`), adds no puts here.

    `block_sizes` are the per-group block sizes, indexed like
    `req_meta.block_ids`.
    """
    mamba_tails = [
        put.num_tokens
        for put in req_meta.boundary_puts or []
        if put.group_id in coord.mamba_group_ids
        and put.num_tokens % block_sizes[put.group_id]
    ]
    # The tail is due on the save that first covers the prompt, or when Mamba
    # hands off its checkpoint state.
    if not mamba_tails and not req_meta.publish_partial_tail:
        return []
    prompt_tokens = req_meta.num_prompt_tokens
    completed = req_meta.completed_token_len
    assert prompt_tokens is not None and completed is not None
    if req_meta.max_offload_tokens is not None:
        completed = min(completed, req_meta.max_offload_tokens)
    hash_block_size = coord.hash_block_size
    boundary = get_reusable_prefix_length(
        prompt_tokens,
        num_hash_lookahead_tokens=coord.num_hash_lookahead_tokens,
        alignment_tokens=hash_block_size,
    )
    if not req_meta.publish_partial_tail and boundary not in mamba_tails:
        return []
    num_hashes = len(req_meta.block_hashes)
    if not 0 < boundary <= completed or boundary // hash_block_size > num_hashes:
        return []
    start = boundary // coord.lcm_block_size * coord.lcm_block_size
    puts: list[BoundaryPut] = []
    for group_id, block_size in enumerate(block_sizes):
        if group_id in coord.mamba_group_ids:
            continue
        group_blocks = req_meta.block_ids[group_id]
        for block_idx in range(start // block_size, cdiv(boundary, block_size)):
            if block_idx >= len(group_blocks):
                break
            block_id = group_blocks[block_idx]
            if block_id == NULL_BLOCK_ID:
                continue
            num_tokens = min((block_idx + 1) * block_size, boundary)
            puts.append(BoundaryPut(group_id, block_id, num_tokens))
    return puts


class MooncakeStoreScheduler:
    """Scheduler-side component for MooncakeStoreConnector."""

    store_intermediate_checkpoints = False
    _max_gpu_save_blocks: int | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        kvc_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get("lookup_async", False)
        # Skips lookup CPU cost on instances that never load KV from the store.
        self.enable_lookup = kvc_extra_config.get("enable_lookup", True)
        self.save_decode_cache = kvc_extra_config.get("save_decode_cache", False)
        self.store_intermediate_checkpoints = (
            kvc_extra_config.get("store_intermediate_checkpoints") is True
        )
        self.remove_superseded_checkpoints = retirement_enabled(kvc_extra_config)
        max_gpu_save_blocks = kvc_extra_config.get("max_gpu_save_blocks")
        if max_gpu_save_blocks is not None and (
            type(max_gpu_save_blocks) is not int or max_gpu_save_blocks < 1
        ):
            raise ValueError("max_gpu_save_blocks must be a positive integer")
        self._max_gpu_save_blocks = max_gpu_save_blocks
        self._gpu_save_refs_by_arena: dict[int, int] = {}
        if max_gpu_save_blocks is not None:
            logger.info(
                "Mooncake Store GPU save budget: %d refs/arena", max_gpu_save_blocks
            )
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = bool(
            kv_event_config and kv_event_config.enable_kv_cache_events
        )
        self.client = LookupKeyClient(vllm_config)
        self.kv_cache_config = kv_cache_config
        self._store_group_ids = kv_cache_config.prefix_cacheable_group_ids
        # Map scheduler group IDs to store group indices. Groups outside the
        # store projection, such as the QSA ring, map to None and are skipped.
        self._store_group_id_by_kv_cache_group_id = {
            group_id: store_group_id
            for store_group_id, group_id in enumerate(self._store_group_ids)
        }
        store_groups = kv_cache_config.prefix_cacheable_groups

        # Align with the engine's own scheduler_block_size and hash_block_size.
        self._block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        mamba_groups = {
            group_id: group
            for group_id, group in enumerate(store_groups)
            if is_mamba_group(group)
        }
        self._boundary_state_group_ids = frozenset(mamba_groups)
        if (
            self.save_decode_cache
            and mamba_groups
            and kv_cache_config.prefix_cache_retention_interval == 0
        ):
            # Decode checkpoints become reusable Store boundaries.
            kv_cache_config.prefix_cache_retention_interval = self._block_size

        # Mirrors MooncakeStoreConnector._capacity_only.
        self._capacity_only = (
            self.kv_role == "kv_consumer"
            and not self.enable_lookup
            and not self.save_decode_cache
        )
        self._store_coord: MooncakeStoreCoordinator | None = None
        self.enable_partial_hash_hits = False
        if not self._capacity_only:
            assert all(map(is_mamba_prefix_caching_group, mamba_groups.values())), (
                "MooncakeStoreScheduler requires prefix caching for Mamba layers"
            )
            self._store_coord = MooncakeStoreCoordinator.from_kv_cache_config(
                kv_cache_config, vllm_config, self._block_size, self._hash_block_size
            )
            self.enable_partial_hash_hits = self._store_coord.enable_partial_hash_hits

        self._gpu_block_pools: dict[int, BlockPool] = {}
        self._num_workers = vllm_config.parallel_config.world_size
        self._next_store_job_id = 0
        # store_job_id -> (referenced blocks by arena, pending ranks)
        self._pinned_saves: dict[int, tuple[dict[int, list[int]], int]] = {}

        # Per-request state
        self.load_specs: dict[str, LoadSpec] = {}  # to be loaded
        # Save progress starts when a request is scheduled for compute.
        self._request_trackers: dict[str, RequestTracker] = {}
        self._unfinished_requests: dict[str, tuple[Request, tuple[list[int], ...]]] = {}
        self._unfinished_request_ids: set[str] = set()
        # Requests whose store load failed. The lookup may keep reporting the
        # hit while the GET keeps failing, so they skip the store from then on
        # and recompute locally instead of reloading in a loop.
        self._load_failed_req_ids: set[str] = set()
        # MultiConnector merges Store and direct P/D responses. Attribute
        # failed receives only to actual, outstanding async Store loads.
        self._pending_async_store_loads: set[str] = set()
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}
        self._finished_lookahead_metas: dict[str, ReqMeta] = {}
        # Each pending checkpoint holds one reference per exact Mamba source.
        self._intermediate_offloads: dict[str, dict[int, dict[int, int]]] = {}

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self.bind_gpu_block_pools({0: gpu_block_pool})

    def bind_gpu_block_pools(self, pools: dict[int, BlockPool]) -> None:
        if self._capacity_only:
            return
        assert self._store_coord is not None
        missing = {g.arena_id for g in self._store_coord.kv_cache_groups} - pools.keys()
        if missing:
            raise ValueError(
                f"Mooncake Store missing GPU block pools: {sorted(missing)}"
            )
        if (
            self._pinned_saves or self._intermediate_offloads
        ) and pools != self._gpu_block_pools:
            raise ValueError("Cannot rebind Mooncake Store pools with pinned saves")
        self._gpu_block_pools = dict(pools)

    def _pin_save_blocks(
        self,
        store_job_id: int,
        group_blocks: Iterable[tuple[int, int]],
        held: dict[int, int] | None = None,
    ) -> bool:
        assert self._gpu_block_pools, "GPU block pools must be bound before saving"
        assert self._store_coord is not None
        groups = self._store_coord.kv_cache_groups
        by_arena: dict[int, list[int]] = {}
        for group_id, block_id in group_blocks:
            by_arena.setdefault(groups[group_id].arena_id, []).append(block_id)
        pinned = {arena: list(dict.fromkeys(ids)) for arena, ids in by_arena.items()}
        owners: dict[tuple[int, int], int] = {}
        for group, block in (held or {}).items():
            owners.setdefault((groups[group].arena_id, block), group)
        fresh = {
            a: [b for b in ids if (a, b) not in owners] for a, ids in pinned.items()
        }
        limit = self._max_gpu_save_blocks
        if limit is not None and any(
            self._gpu_save_refs_by_arena.get(arena, 0) + len(ids) > limit
            for arena, ids in fresh.items()
        ):
            return False
        for arena, ids in fresh.items():
            pool = self._gpu_block_pools[arena]
            pool.touch([pool.blocks[block_id] for block_id in ids])
            if limit is not None:
                self._gpu_save_refs_by_arena[arena] = self._gpu_save_refs_by_arena.get(
                    arena, 0
                ) + len(ids)
        if pinned:
            self._pinned_saves[store_job_id] = (pinned, self._num_workers)
        if held is not None:
            for arena, ids in pinned.items():
                for block in ids:
                    if (owner := owners.get((arena, block))) is not None:
                        del held[owner]
        return True

    def _lookup_align(self) -> int:
        # Fine-grained hits may land on a hash boundary inside a block; without
        # partial hits, prefixes shorter than one physical block are skipped.
        return (
            self._hash_block_size if self.enable_partial_hash_hits else self._block_size
        )

    def start_lookup_prefetch(self, request: Request) -> None:
        """Start an async lookup as soon as the request is added, so it can
        complete while the request waits to be scheduled."""
        if (
            not self.enable_lookup
            or not self.lookup_async
            or request.skip_reading_external_kv
            or request.request_id in self._load_failed_req_ids
            or request.num_tokens < self._lookup_align()
            or not request.block_hashes
        ):
            return
        self.client.prefetch(
            request.request_id, request.num_tokens, request.block_hashes
        )

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Check for external KV cache hit.

        Returns `(None, False)` when an async lookup is still in flight,
        signaling the scheduler to retry this request on a later step.
        """
        if not self.enable_lookup or request.request_id in self._load_failed_req_ids:
            return 0, False

        if request.num_tokens < self._lookup_align():
            return 0, False

        lookup_result = self.client.lookup(
            request.request_id,
            request.num_tokens,
            request.block_hashes,
            non_block=self.lookup_async,
        )
        if lookup_result is None:
            # Lookup not ready yet; scheduler will retry on a later step.
            return None, False
        num_external_hit_tokens = lookup_result.hit_length
        if lookup_result.intermediate_checkpoint and (
            not self.store_intermediate_checkpoints
            or num_computed_tokens
            or not 0 < num_external_hit_tokens < request.num_tokens
        ):
            # An intermediate load needs fresh destinations in every group.
            self.load_specs.pop(request.request_id, None)
            return 0, False

        if num_external_hit_tokens < num_computed_tokens:
            need_to_allocate = 0
        else:
            need_to_allocate = num_external_hit_tokens - num_computed_tokens

        logger.debug(
            "Reqid: %s, Total tokens %d, kvpool hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        if need_to_allocate <= 0:
            return 0, False

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=False,
            tail_key_boundaries=lookup_result.tail_key_boundaries,
            intermediate_checkpoint=lookup_result.intermediate_checkpoint,
            request_end=request.num_tokens,
        )

        return need_to_allocate, self.load_async

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        """Update state after block allocation."""
        # The lookup is consumed; a reschedule (e.g. after a failed load) must
        # not reuse its hit.
        self.client.discard(request.request_id)
        local_block_ids: tuple[list[int], ...] = ()
        if num_external_tokens > 0:
            local_block_ids = blocks.get_block_ids(
                group_ids=self._store_group_ids,
            )

        self._unfinished_requests[request.request_id] = (request, local_block_ids)
        self._unfinished_request_ids.add(request.request_id)

        if request.request_id not in self.load_specs:
            return

        if num_external_tokens == 0:
            self.load_specs[request.request_id].can_load = False
            return

        assert (
            num_external_tokens > 0
            and num_external_tokens
            == self.load_specs[request.request_id].kvpool_cached_tokens
            - self.load_specs[request.request_id].vllm_cached_tokens
        ), (
            f"Mismatch in number of tokens: {num_external_tokens} vs "
            f"{self.load_specs[request.request_id].kvpool_cached_tokens} - "
            f"{self.load_specs[request.request_id].vllm_cached_tokens}"
            f" for request {request.request_id}"
        )

        self.load_specs[request.request_id].can_load = True

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> MooncakeStoreConnectorMetadata:
        """Build connector metadata for this scheduler step."""
        is_consumer = self.kv_role == "kv_consumer"
        can_process_cached = not is_consumer or self.save_decode_cache

        for finished_req_id in scheduler_output.finished_req_ids:
            if self.store_intermediate_checkpoints:
                self._drop_intermediate_offloads(finished_req_id)
            self.load_specs.pop(finished_req_id, None)
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._unfinished_request_ids.discard(finished_req_id)
            self._load_failed_req_ids.discard(finished_req_id)
            self._pending_async_store_loads.discard(finished_req_id)

        preempted_ids = scheduler_output.preempted_req_ids or set()
        for req_id in preempted_ids:
            entry = self._unfinished_requests.get(req_id)
            if entry is not None and entry[0].status != RequestStatus.PREEMPTED:
                continue  # Already re-admitted; the state is the new attempt's.
            if self.store_intermediate_checkpoints:
                self._drop_intermediate_offloads(req_id)
            self.client.discard(req_id)
            self.load_specs.pop(req_id, None)
            self._request_trackers.pop(req_id, None)
            self._unfinished_requests.pop(req_id, None)

        meta = MooncakeStoreConnectorMetadata(
            self._unfinished_request_ids,
            preempted_ids,
        )

        # Handle new requests
        for request in scheduler_output.scheduled_new_reqs:
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            assert request.req_id in self._unfinished_requests
            request_tuple = self._unfinished_requests.get(request.req_id)
            request_real = request_tuple[0]  # type: ignore[index]

            unfolded_block_ids = tuple(
                request.block_ids[group_id].copy() for group_id in self._store_group_ids
            )

            prefill_tokens = request.prefill_token_ids
            request_tracker = RequestTracker(
                req_id=request.req_id,
                token_len=num_tokens_to_compute,
                allocated_block_ids=unfolded_block_ids,
                num_saved_tokens=0,
                token_ids=(
                    prefill_tokens[:num_tokens_to_compute]
                    if self.enable_kv_events
                    else None
                ),
                prefill_end_tokens=len(prefill_tokens),
                max_offload_tokens=get_max_offload_tokens(
                    request_real.kv_transfer_params
                ),
                admitted_tokens=request.num_computed_tokens,
            )
            self._request_trackers[request.req_id] = request_tracker

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._hash_block_size,
                load_spec=load_spec,
                # A consumer may write decode KV without becoming a prefill
                # producer. Loads are still carried by the same metadata.
                skip_save=is_consumer,
                block_hashes=request_real.block_hashes,
                num_prompt_tokens=request_real.num_prompt_tokens,
                save_partial_tail=self.enable_partial_hash_hits,
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        # Handle cached (running) requests
        cached_reqs = scheduler_output.scheduled_cached_reqs
        if can_process_cached:
            for i, req_id in enumerate(cached_reqs.req_ids):
                new_block_ids = cached_reqs.new_block_ids[i]
                if new_block_ids:
                    new_block_ids = tuple(
                        new_block_ids[group_id] for group_id in self._store_group_ids
                    )

                # Decode/chunked request
                request_tracker = self._request_trackers[req_id]
                num_computed_token = cached_reqs.num_computed_tokens[i]
                # Use the tracker's snapshot of the prefill range so resumed
                # requests keep saving past the original prompt boundary.
                prefill_end = request_tracker.prefill_end_tokens
                is_decode = num_computed_token >= prefill_end
                if is_decode and not self.save_decode_cache:
                    continue

                num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
                req_tuple = self._unfinished_requests.get(req_id)
                if req_tuple:
                    unfinished_req = req_tuple[0]
                    num_current_tokens = request_tracker.token_len
                    new_token_ids = unfinished_req.all_token_ids[
                        num_current_tokens : num_current_tokens + num_new_tokens
                    ]
                    request_tracker.token_len += len(new_token_ids)
                    if request_tracker.token_ids is not None:
                        request_tracker.token_ids.extend(new_token_ids)
                else:
                    raise ValueError(f"Request {req_id} is not in _unfinished_requests")
                # A block is usually allocated before the step that fills
                # it, so reaching a save boundary does not imply that this
                # step has new block ids.
                if new_block_ids:
                    request_tracker.update(new_block_ids)
                if is_consumer and not is_decode:
                    continue

                req_meta = ReqMeta.from_request_tracker(
                    request_tracker,
                    self._block_size,
                    self._hash_block_size,
                    load_spec=None,
                    skip_save=False,
                    block_hashes=unfinished_req.block_hashes,
                    num_prompt_tokens=unfinished_req.num_prompt_tokens,
                    save_partial_tail=self.enable_partial_hash_hits,
                )

                if req_meta is not None:
                    meta.add_request(req_meta)

        # Handle requests with pending load specs not yet scheduled
        request_ids = [req.req_id for req in scheduler_output.scheduled_new_reqs]
        for request_id, (
            unfinished_req,
            block_ids,
        ) in self._unfinished_requests.items():
            if request_id not in request_ids and request_id not in cached_reqs.req_ids:
                load_spec = self.load_specs.pop(request_id, None)
                # A load spec may have been proposed by this connector's
                # lookup but rejected by MultiConnector in favor of another
                # connector. Only the chosen connector may issue the pending
                # load; the normal store path gets its blocks later from
                # SchedulerOutput once the request is actually scheduled.
                if load_spec is None or not load_spec.can_load:
                    continue
                num_tokens_to_compute = load_spec.kvpool_cached_tokens
                request_tracker = RequestTracker(
                    req_id=request_id,
                    token_len=num_tokens_to_compute,
                    allocated_block_ids=block_ids,
                    num_saved_tokens=0,
                )
                req_meta = ReqMeta.from_request_tracker(
                    request_tracker,
                    self._block_size,
                    self._hash_block_size,
                    load_spec=load_spec,
                    skip_save=None,
                    block_hashes=unfinished_req.block_hashes,
                    num_prompt_tokens=unfinished_req.num_prompt_tokens,
                )
                if req_meta is not None:
                    meta.add_request(req_meta)
                    if (
                        self.load_async
                        and req_meta.load_spec is not None
                        and req_meta.load_spec.can_load
                    ):
                        self._pending_async_store_loads.add(request_id)

        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        if (
            block_state is not None
            and block_state.boundary_state_offloads
            and can_process_cached
        ):
            self._handle_boundary_state_offloads(
                block_state.boundary_state_offloads, meta
            )

        self._apply_current_save_block_ids(meta, scheduler_output)
        if self.store_intermediate_checkpoints and not is_consumer:
            self._emit_intermediate_offloads(meta, scheduler_output)

        # Finish-time handoffs arrive after the producing step's metadata was
        # built. Their exact blocks were pinned when they were registered, so
        # they remain valid after request cleanup and need no current snapshot.
        for req_meta in self._finished_partial_tail_metas.values():
            meta.add_request(req_meta)
        self._finished_partial_tail_metas.clear()
        for req_meta in self._finished_lookahead_metas.values():
            meta.add_request(req_meta)
        self._finished_lookahead_metas.clear()

        if not self._capacity_only:
            self._reference_save_blocks(meta.requests)
        return meta

    def _apply_current_save_block_ids(
        self,
        meta: MooncakeStoreConnectorMetadata,
        scheduler_output: SchedulerOutput,
    ) -> None:
        """Replace append-only mirrors with the core's current block tables."""
        save_metas = [req_meta for req_meta in meta.requests if req_meta.can_save]
        if not save_metas:
            return

        block_state = scheduler_output.kv_connector_block_state
        assert block_state is not None, (
            "Current block tables are required for Mooncake store jobs"
        )
        for req_meta in save_metas:
            block_ids = block_state.get_block_ids(req_meta.req_id)
            assert block_ids is not None, (
                f"Missing current block table for store request {req_meta.req_id}"
            )
            req_meta.block_ids = tuple(
                block_ids[group_id] for group_id in self._store_group_ids
            )

    def _reference_save_blocks(self, requests: list[ReqMeta]) -> None:
        """Take a GPU block reference for every store job this step emits.

        The worker DMAs out of these blocks after the step that scheduled them,
        so a reference keeps them out of the free queue even once the request
        itself is freed, until every rank reports the job done.
        """
        coord = self._store_coord
        assert coord is not None
        block_sizes = [g.block_size for g in coord.kv_cache_groups]
        for req_meta in requests:
            if not req_meta.can_save:
                continue
            if req_meta.store_job_id is not None:
                assert req_meta.store_job_id in self._pinned_saves
                continue
            if tail := _partial_tail_non_mamba_puts(coord, req_meta, block_sizes):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
            if (
                req_meta.max_offload_tokens is not None
                and not req_meta.token_len_chunk
                and not req_meta.boundary_puts
            ):
                req_meta.can_save = False
                continue
            if self.enable_kv_events and coord.num_hash_lookahead_tokens:
                request, _ = self._unfinished_requests[req_meta.req_id]
                req_meta.num_hash_lookahead_tokens = coord.num_hash_lookahead_tokens
                req_meta.token_ids = list(
                    request.all_token_ids[
                        req_meta.token_ids_start : req_meta.token_len_chunk
                        + coord.num_hash_lookahead_tokens
                    ]
                )
            group_blocks = [
                (put.group_id, put.block_id) for put in req_meta.boundary_puts or []
            ]
            assert all(block_id != NULL_BLOCK_ID for _, block_id in group_blocks), (
                "A null block cannot back a boundary put"
            )
            if req_meta.token_len_chunk:
                # Normal prefix save: pin all non-Mamba sources for retries.
                # Every allocated block is referenced, not just the ones covering
                # this job's token range: a rank resumes from its own last
                # successful offset, which lags the scheduler's whenever a save was
                # skipped or failed, so it may read anywhere below the range.
                group_blocks.extend(
                    (group_id, block_id)
                    for group_id, group in enumerate(req_meta.block_ids)
                    if group_id not in self._boundary_state_group_ids
                    for block_id in group
                    if block_id != NULL_BLOCK_ID
                )
            store_job_id = self._next_store_job_id
            tracker = self._request_trackers.get(req_meta.req_id)
            if not self._pin_save_blocks(store_job_id, group_blocks):
                req_meta.can_save = False
                req_meta.boundary_puts = None
                # Retry on a later eligible prefill step while sources exist.
                if tracker is not None and (
                    req_meta.token_len_chunk or req_meta.publish_partial_tail
                ):
                    tracker.num_saved_tokens = req_meta.token_ids_start
                    if req_meta.publish_partial_tail:
                        tracker.partial_tail_sent = False
                continue
            self._next_store_job_id += 1
            req_meta.store_job_id = store_job_id
            mark_prompt_retirement(self, tracker, req_meta)

    def register_finished_lookahead_save(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> None:
        """Pin and queue KV newly eligible for saving after the final hash update."""
        if self.kv_role == "kv_consumer" and not self.save_decode_cache:
            return
        coord = self._store_coord
        assert coord is not None
        if not coord.num_hash_lookahead_tokens:
            return
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return
        save_limit = (
            request.num_tokens if self.save_decode_cache else tracker.prefill_end_tokens
        )
        in_flight_tokens = (
            request.num_in_flight_tokens - request.num_stale_output_tokens
        )
        completed_tokens = request.num_computed_tokens - in_flight_tokens
        tracker.token_len = min(completed_tokens, save_limit)
        if tracker.token_ids is not None:
            tracker.token_ids = request.all_token_ids[: tracker.token_len]
        req_meta = ReqMeta.from_request_tracker(
            tracker,
            self._block_size,
            self._hash_block_size,
            block_hashes=request.block_hashes,
            num_prompt_tokens=request.num_prompt_tokens,
        )
        if req_meta is None:
            return
        assert request.request_id not in self._finished_lookahead_metas
        req_meta.block_ids = tuple(
            block_ids[group_id].copy() for group_id in self._store_group_ids
        )
        self._reference_save_blocks([req_meta])
        if req_meta.store_job_id in self._pinned_saves:
            self._finished_lookahead_metas[request.request_id] = req_meta

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Queue and pin a finish-time tail for the next connector step."""
        if self.kv_role == "kv_consumer" or not partial_tail_offloads:
            return False
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None or not any(block_ids):
            return False
        boundaries = {boundary for _, _, boundary in partial_tail_offloads}
        if len(boundaries) != 1:
            raise ValueError(
                "Partial-tail offloads for one request must share a boundary"
            )
        boundary_tokens = next(iter(boundaries))
        if boundary_tokens > tracker.prefill_end_tokens:
            return False
        if (
            tracker.max_offload_tokens is not None
            and boundary_tokens > tracker.max_offload_tokens
        ):
            return False

        mamba_puts: list[BoundaryPut] = []
        for group_id, block_id, boundary in partial_tail_offloads:
            store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
            if store_group_id not in self._boundary_state_group_ids:
                return False
            if block_id == NULL_BLOCK_ID:
                return False
            mamba_puts.append(BoundaryPut(store_group_id, block_id, boundary))
        req_meta = ReqMeta(
            req_id=request.request_id,
            token_len_chunk=0,
            block_ids=tuple(
                block_ids[group_id].copy() for group_id in self._store_group_ids
            ),
            block_hashes=list(request.block_hashes),
            can_save=True,
            num_prompt_tokens=request.num_prompt_tokens,
            prefill_end_tokens=tracker.prefill_end_tokens,
            boundary_puts=mamba_puts,
            completed_token_len=request.num_computed_tokens,
            max_offload_tokens=tracker.max_offload_tokens,
        )
        coord = self._store_coord
        assert coord is not None
        req_meta.boundary_puts = [
            *_partial_tail_non_mamba_puts(
                coord,
                req_meta,
                [g.block_size for g in coord.kv_cache_groups],
            ),
            *mamba_puts,
        ]
        assert request.request_id not in self._finished_partial_tail_metas
        store_job_id = self._next_store_job_id
        if not self._pin_save_blocks(
            store_job_id,
            ((put.group_id, put.block_id) for put in req_meta.boundary_puts),
        ):
            return False
        self._next_store_job_id += 1
        mark_prompt_retirement(self, tracker, req_meta)

        req_meta.store_job_id = store_job_id
        self._finished_partial_tail_metas[request.request_id] = req_meta
        tracker.has_pending_offload = True
        # The store job owns exact block refs, so request cleanup need not wait.
        return False

    def _handle_boundary_state_offloads(
        self,
        offloads: dict[str, list[tuple[int, int, int]]],
        meta: MooncakeStoreConnectorMetadata,
    ) -> None:
        """Attach exact boundary-state blocks to store jobs for this step.

        Flushed in the step they arrive: the CoW copy is enqueued before the
        connector event records, so this step's event fences the exact block.
        Entries ride the request's save meta when present, else an
        offload-only ReqMeta (`token_len_chunk=0` skips the normal save,
        `can_save=True` takes the normal enqueue and store-job pinning path).
        """
        save_metas = {m.req_id: m for m in meta.requests if m.can_save}
        for req_id, entries in offloads.items():
            tracker = self._request_trackers.get(req_id)
            req_tuple = self._unfinished_requests.get(req_id)
            if tracker is None or req_tuple is None:
                # Request finished/preempted within this step; its blocks are
                # going away, so the offload is conservatively dropped.
                logger.debug("Dropping boundary-state offload for request %s", req_id)
                continue
            accepted: list[BoundaryPut] = []
            for group_id, block_id, boundary_tokens in entries:
                if (
                    tracker.max_offload_tokens is not None
                    and boundary_tokens > tracker.max_offload_tokens
                ):
                    continue
                is_decode_boundary = boundary_tokens > tracker.prefill_end_tokens
                if is_decode_boundary and not self.save_decode_cache:
                    continue
                if not is_decode_boundary and self.kv_role == "kv_consumer":
                    continue
                if block_id == NULL_BLOCK_ID:
                    continue
                store_group_id = self._store_group_id_by_kv_cache_group_id.get(group_id)
                if store_group_id not in self._boundary_state_group_ids:
                    continue
                if self.store_intermediate_checkpoints and self._is_intermediate(
                    req_tuple[0], boundary_tokens
                ):
                    self._hold_intermediate_offload(
                        req_id, store_group_id, block_id, boundary_tokens
                    )
                    continue
                accepted.append(BoundaryPut(store_group_id, block_id, boundary_tokens))
            if not accepted:
                continue
            tracker.has_pending_offload = True
            if (req_meta := save_metas.get(req_id)) is not None:
                req_meta.boundary_puts = accepted
                continue
            meta.add_request(
                ReqMeta(
                    req_id=req_id,
                    token_len_chunk=0,
                    block_ids=tracker.allocated_block_ids,
                    block_hashes=req_tuple[0].block_hashes,
                    can_save=True,
                    num_prompt_tokens=req_tuple[0].num_prompt_tokens,
                    prefill_end_tokens=tracker.prefill_end_tokens,
                    boundary_puts=accepted,
                    completed_token_len=tracker.token_len,
                    max_offload_tokens=tracker.max_offload_tokens,
                )
            )

    def _is_intermediate(self, request: Request, boundary: int) -> bool:
        coord = self._store_coord
        assert coord is not None
        return (
            0 < boundary < coord.intermediate_checkpoint_limit
            and boundary % coord.hash_block_size == 0
            and boundary
            < get_reusable_prefix_length(
                request.num_prompt_tokens,
                coord.num_hash_lookahead_tokens,
                coord.hash_block_size,
            )
        )

    def _hold_intermediate_offload(
        self, req_id: str, group: int, block_id: int, boundary: int
    ) -> None:
        assert self._store_coord is not None
        if group in self._intermediate_offloads.get(req_id, {}).get(boundary, {}):
            return  # First exact handoff owns the reference for this group.
        arena = self._store_coord.kv_cache_groups[group].arena_id
        limit = self._max_gpu_save_blocks
        if limit is not None:
            used = self._gpu_save_refs_by_arena.get(arena, 0)
            if used >= limit:
                return
            self._gpu_save_refs_by_arena[arena] = used + 1
        pool = self._gpu_block_pools[arena]
        pool.touch([pool.blocks[block_id]])
        blocks = self._intermediate_offloads.setdefault(req_id, {}).setdefault(
            boundary, {}
        )
        blocks[group] = block_id

    def _release_intermediate_blocks(self, blocks: dict[int, int]) -> None:
        assert self._store_coord is not None
        for group, block_id in blocks.items():
            arena = self._store_coord.kv_cache_groups[group].arena_id
            pool = self._gpu_block_pools[arena]
            pool.free_blocks([pool.blocks[block_id]])
            if self._max_gpu_save_blocks is not None:
                self._gpu_save_refs_by_arena[arena] -= 1

    def _drop_intermediate_offloads(self, req_id: str) -> None:
        for blocks in self._intermediate_offloads.pop(req_id, {}).values():
            self._release_intermediate_blocks(blocks)

    def _emit_intermediate_offloads(
        self, meta: MooncakeStoreConnectorMetadata, output: SchedulerOutput
    ) -> None:
        state = output.kv_connector_block_state
        if state is None or not self._intermediate_offloads:
            return
        coord = self._store_coord
        assert coord is not None
        sizes = [group.block_size for group in coord.kv_cache_groups]
        token_trimmed_groups = coord.token_trimmed_groups
        active = (
            output.num_scheduled_tokens.keys() | state.boundary_state_offloads.keys()
        )
        loading = {m.req_id for m in meta.requests if m.load_spec is not None}
        for req_id in sorted(active & self._intermediate_offloads.keys()):
            request = self._unfinished_requests[req_id][0]
            # The event fences this scheduled prefill. Never count speculative
            # or generated tokens toward a shared prompt's proof.
            tracker = self._request_trackers[req_id]
            completed = min(tracker.token_len, request.num_prompt_tokens)
            if tracker.max_offload_tokens is not None:
                completed = min(completed, tracker.max_offload_tokens)
            current = state.get_block_ids(req_id)
            if current is None or req_id in loading:
                continue
            anchors = self._intermediate_offloads[req_id]
            for boundary, mamba in list(anchors.items()):
                if boundary // coord.hash_block_size > len(request.block_hashes):
                    if completed == request.num_prompt_tokens:
                        self._release_intermediate_blocks(anchors.pop(boundary))
                    continue
                keys = coord.intermediate_checkpoint_keys(
                    boundary, request.block_hashes
                )
                if keys is None:
                    self._release_intermediate_blocks(anchors.pop(boundary))
                    continue
                # Only layouts with verified trimmed views can save part of a page.
                ready = max(
                    end if g in token_trimmed_groups else (page + 1) * sizes[g]
                    for (g, page), end in keys.items()
                )
                if ready > completed or mamba.keys() != self._boundary_state_group_ids:
                    if completed == request.num_prompt_tokens:
                        self._release_intermediate_blocks(anchors.pop(boundary))
                    continue
                puts = []
                for (g, page), end in keys.items():
                    blocks = current[self._store_group_ids[g]]
                    if page >= len(blocks) or blocks[page] == NULL_BLOCK_ID:
                        break
                    puts.append(BoundaryPut(g, blocks[page], end))
                else:
                    puts.extend(BoundaryPut(g, b, boundary) for g, b in mamba.items())
                    job = self._next_store_job_id
                    sources = ((p.group_id, p.block_id) for p in puts)
                    if not self._pin_save_blocks(job, sources, held=mamba):
                        self._release_intermediate_blocks(anchors.pop(boundary))
                        continue
                    self._next_store_job_id += 1
                    meta.add_request(
                        ReqMeta(
                            req_id=req_id,
                            token_len_chunk=0,
                            block_ids=(),
                            block_hashes=request.block_hashes[
                                : max(keys.values()) // coord.hash_block_size
                            ],
                            can_save=True,
                            store_job_id=job,
                            boundary_puts=puts,
                            intermediate_checkpoint=True,
                            completed_token_len=completed,
                        )
                    )
                self._release_intermediate_blocks(anchors.pop(boundary))
            if not anchors:
                del self._intermediate_offloads[req_id]

    def has_pending_read(self, req_id: str) -> bool:
        return req_id in self._pending_async_store_loads

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Record failed loads and drop the block references of store jobs
        every rank has finished."""
        # Failure and all-rank drain can arrive in separate outputs.
        # Record the former before consuming the latter; the engine still
        # owns drain, freeing and local recompute or terminal failure.
        if connector_output.failed_recving and self._pending_async_store_loads:
            for req_id in connector_output.failed_recving:
                if (
                    req_id not in self._pending_async_store_loads
                    or req_id in self._load_failed_req_ids
                ):
                    continue
                self._load_failed_req_ids.add(req_id)
                logger.warning(
                    "Mooncake Store async KV load failed; bypassing shared KV reads "
                    "for request_id=%s on reschedule",
                    req_id,
                )
        if connector_output.finished_recving and self._pending_async_store_loads:
            self._pending_async_store_loads.difference_update(
                connector_output.finished_recving
            )

        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeStoreWorkerMetadata):
            return
        for store_job_id, count in meta.completed_saves.items():
            pinned = self._pinned_saves.get(store_job_id)
            if pinned is None:
                # The job referenced no blocks, so nothing was recorded for it.
                continue
            blocks, remaining = pinned
            remaining -= count
            if remaining > 0:
                self._pinned_saves[store_job_id] = (blocks, remaining)
                continue
            assert remaining == 0, (
                f"store job {store_job_id} reported by too many ranks"
            )
            del self._pinned_saves[store_job_id]
            # Tail-first, as elsewhere, so the shared prefix is evicted last.
            for arena, ids in blocks.items():
                pool = self._gpu_block_pools[arena]
                pool.free_blocks(pool.blocks[block_id] for block_id in reversed(ids))
                if self._max_gpu_save_blocks is not None:
                    self._gpu_save_refs_by_arena[arena] -= len(ids)

    def has_pending_push_work(self) -> bool:
        """Keep the engine stepping while any store job still holds block refs.

        Completions only reach the scheduler as worker metadata on a step, so an
        engine that quiesced with jobs in flight would leave those references
        held indefinitely. Nothing else keeps it alive now that a finishing
        request no longer defers its own free.
        """
        return bool(self._pinned_saves)

    def reset_store(self) -> bool:
        """Trigger a global `remove_all(force=True)` on the Mooncake master.

        Routes through the existing LookupKey ZMQ admin channel to worker
        rank 0, which owns the `MooncakeDistributedStore` handle.

        Ordering assumption: caller (typically
        `Scheduler.reset_connector_cache`, invoked via
        `reset_prefix_cache(reset_connector=True)`) MUST ensure no
        in-flight Mooncake lookups or transfers. For RL workflows this is
        satisfied at the step boundary after weight updates and rollout
        drain. Violating this can allow stale KV to be served on the next
        request, defeating the hard-reset guarantee.

        Returns True on ACK from worker, False on NACK or RPC error.
        """
        try:
            ok = self.client.reset()
            if ok:
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
