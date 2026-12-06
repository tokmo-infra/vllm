# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""Scheduler-side logic for MooncakeStoreConnector."""

import time
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
)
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
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.session_retention import (  # noqa: E501
    SessionRetentionConfig,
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
    BlockHash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    get_mamba_prefill_checkpoint_position,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# Upper bound on requests tracked for consumed partial-tail keys.
_MAX_CONSUMED_TAIL_REQS = 65536


@dataclass
class _PendingSessionCheckpoint:
    request: str
    num_tokens: int
    hashes: list[BlockHash]
    ranks: dict[int, bool] = field(default_factory=dict)
    retry_at: float = 0
    wait_for_request_end: bool = False
    action: str | None = None
    future: Future[dict[str, Any]] | None = None


@dataclass
class _PendingSessionCommand:
    command: dict[str, Any]
    future: Future[dict[str, Any]]
    retry_at: float = 0


@dataclass
class _PendingSessionAdmission:
    boundary: int
    digest: str
    future: Future[dict[str, Any]]
    command: dict[str, Any]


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
      `boundary` plus the group's EAGLE proof margin (`proof_end`). Each
      block is keyed by the hash at its end, clipped to `proof_end`.

    Groups whose proof is not computed yet are omitted. For example, with LCM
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
    hash_block_size = coord.hash_block_size
    # Core drops the Mamba checkpoint whenever EAGLE block drop is on, whichever
    # groups carry the eagle flag.
    boundary = get_mamba_prefill_checkpoint_position(
        prompt_tokens,
        hash_block_size,
        coord.use_eagle,
        coord.num_hash_lookahead_tokens,
    )
    # Any other sub-block Mamba hand-off is a shared-prefix junction. Its
    # attention KV, EAGLE proof included, ends on an attention block end no later
    # than this checkpoint's proof, so the normal and prompt-tail saves store it.
    if not req_meta.publish_partial_tail and boundary not in mamba_tails:
        return []
    num_hashes = len(req_meta.block_hashes)
    if boundary == 0 or boundary // hash_block_size > num_hashes:
        return []
    start = boundary // coord.lcm_block_size * coord.lcm_block_size
    puts: list[BoundaryPut] = []
    for group_id, block_size in enumerate(block_sizes):
        if group_id in coord.mamba_group_ids:
            continue
        proof_end = boundary + coord.eagle_proof_margin_by_group.get(group_id, 0)
        if proof_end > completed or proof_end // hash_block_size > num_hashes:
            continue
        group_blocks = req_meta.block_ids[group_id]
        for block_idx in range(start // block_size, cdiv(proof_end, block_size)):
            if block_idx >= len(group_blocks):
                break
            block_id = group_blocks[block_idx]
            if block_id == NULL_BLOCK_ID:
                continue
            num_tokens = min((block_idx + 1) * block_size, proof_end)
            puts.append(BoundaryPut(group_id, block_id, num_tokens))
    return puts


class MooncakeStoreScheduler:
    """Scheduler-side component for MooncakeStoreConnector."""

    retention_config: SessionRetentionConfig | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        kvc_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.retention_config = SessionRetentionConfig.from_extra_config(
            kvc_extra_config
        )
        self._session_generations: dict[str, int] = {}
        self._session_candidates: dict[str, _PendingSessionCheckpoint] = {}
        self._session_candidate_jobs: set[tuple[str, int, bytes]] = set()
        self._session_save_owners: dict[int, str] = {}
        self._session_save_jobs: dict[str, set[int]] = {}
        self._session_read_ranks: dict[str, set[int]] = {}
        self._session_commands: list[_PendingSessionCommand] = []
        self._session_admissions: dict[str, _PendingSessionAdmission] = {}
        self._cancelled_session_admissions: set[str] = set()
        self._prepared_session_checkpoints: dict[str, tuple[str, int, str]] = {}
        self._warned_missing_session = False
        self.load_async = kvc_extra_config.get("load_async", True)
        self.lookup_async = kvc_extra_config.get("lookup_async", False)
        # Skips lookup CPU cost on instances that never load KV from the store.
        self.enable_lookup = kvc_extra_config.get("enable_lookup", True)
        self.save_decode_cache = kvc_extra_config.get("save_decode_cache", False)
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
            group_id: group.kv_cache_spec
            for group_id, group in enumerate(store_groups)
            if isinstance(group.kv_cache_spec, MambaSpec)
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
            assert all(
                spec.mamba_cache_mode == "align" for spec in mamba_groups.values()
            ), "MooncakeStoreScheduler requires mamba_cache_mode='align'"
            self._store_coord = MooncakeStoreCoordinator.from_kv_cache_config(
                kv_cache_config, vllm_config, self._block_size, self._hash_block_size
            )
            self.enable_partial_hash_hits = self._store_coord.enable_partial_hash_hits

        self._gpu_block_pool: BlockPool | None = None
        self._num_workers = vllm_config.parallel_config.world_size
        self._next_store_job_id = 0
        # store_job_id -> (referenced block ids, ranks yet to report completion)
        self._pinned_saves: dict[int, tuple[list[int], int]] = {}

        # Per-request state
        self.load_specs: dict[str, LoadSpec] = {}  # to be loaded
        # MultiConnector reports merged completions. Attribute failures only
        # to requests for which this connector emitted an actual async load.
        self._pending_async_store_loads: set[str] = set()
        self._bypass_store_reads: set[str] = set()
        # Save progress starts when a request is scheduled for compute.
        self._request_trackers: dict[str, RequestTracker] = {}
        self._unfinished_requests: dict[str, tuple[Request, tuple[list[int], ...]]] = {}
        self._unfinished_request_ids: set[str] = set()
        self._finished_partial_tail_metas: dict[str, ReqMeta] = {}
        self._finished_lookahead_metas: dict[str, ReqMeta] = {}
        # req_id -> (group_id, boundary_tokens) of the partial-tail keys its
        # load read, kept until the request stores a longer tail of its own.
        self._drop_consumed_tails = envs.VLLM_MOONCAKE_STORE_DROP_CONSUMED_TAILS
        self._keep_loaded_tail = envs.VLLM_MOONCAKE_STORE_KEEP_LOADED_TAIL
        self._consumed_tails: OrderedDict[str, list[tuple[int, int]]] = OrderedDict()

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool

    def _lookup_align(self) -> int:
        # Fine-grained hits may land on a hash boundary inside a block; without
        # partial hits, prefixes shorter than one physical block are skipped.
        return (
            self._hash_block_size if self.enable_partial_hash_hits else self._block_size
        )

    @staticmethod
    def _readable_tokens(request: Request) -> int:
        limit = getattr(request, "k31_cache_read_limit", None)
        # Store reserves the request's last token for sampling. A lease boundary
        # is reusable KV, so keep one trailing prompt token in the lookup length;
        # _readable_hashes still excludes every block beyond the live lease.
        return (
            request.num_tokens if limit is None else min(limit + 1, request.num_tokens)
        )

    def _readable_hashes(self, request: Request):
        limit = getattr(request, "k31_cache_read_limit", None)
        if limit is None or limit >= request.num_tokens:
            return request.block_hashes
        return request.block_hashes[: limit // self._hash_block_size]

    def start_lookup_prefetch(self, request: Request) -> None:
        """Start an async lookup as soon as the request is added, so it can
        complete while the request waits to be scheduled."""
        if (
            not self.enable_lookup
            or not self.lookup_async
            or request.skip_reading_external_kv
            or request.request_id in self._bypass_store_reads
            or self._readable_tokens(request) < self._lookup_align()
            or not request.block_hashes
        ):
            return
        self.client.prefetch(
            request.request_id,
            self._readable_tokens(request),
            self._readable_hashes(request),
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
        if (
            self.retention_config is not None
            and self.lookup_async
            and request.session_id
            and not self._admit_session(request)
        ):
            return None, False
        if not self.enable_lookup or request.request_id in self._bypass_store_reads:
            return 0, False
        if self.retention_config is not None:
            self._release_proposed_read(self.load_specs.pop(request.request_id, None))

        if self._readable_tokens(request) < self._lookup_align():
            return 0, False

        lookup_result = self.client.lookup(
            request.request_id,
            self._readable_tokens(request),
            self._readable_hashes(request),
            non_block=self.lookup_async,
        )
        if lookup_result is None:
            # Lookup not ready yet; scheduler will retry on a later step.
            return None, False
        num_external_hit_tokens = lookup_result.hit_length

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
            if lookup_result.read_handle:
                self._submit_session_command(
                    {"action": "release_reader", "reader": lookup_result.read_handle}
                )
            return 0, False

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            kvpool_cached_tokens=num_external_hit_tokens,
            can_load=False,
            tail_key_boundaries=lookup_result.tail_key_boundaries,
            older_tail_boundaries=lookup_result.older_tail_boundaries,
            read_handle=lookup_result.read_handle,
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
        if (
            self.retention_config is not None
            and request.session_id
            and request.request_id not in self._session_generations
        ):
            result = self.client.session_command(
                {
                    "action": "begin",
                    "session": request.session_id,
                    "request": request.request_id,
                }
            )
            self._session_generations[request.request_id] = result["generation"]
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
            self._release_proposed_read(self.load_specs[request.request_id])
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
    ) -> KVConnectorMetadata:
        """Build connector metadata for this scheduler step."""
        if self.retention_config is not None:
            self._cancelled_session_admissions.update(
                scheduler_output.finished_req_ids & self._session_admissions.keys()
            )
            self._poll_session_admissions()
            self._poll_session_commands()
        is_consumer = self.kv_role == "kv_consumer"
        can_process_cached = not is_consumer or self.save_decode_cache

        for finished_req_id in scheduler_output.finished_req_ids:
            self._pending_async_store_loads.discard(finished_req_id)
            self._bypass_store_reads.discard(finished_req_id)
            self.client.discard(finished_req_id)
            self._release_proposed_read(self.load_specs.pop(finished_req_id, None))
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)
            self._unfinished_request_ids.discard(finished_req_id)
            self._consumed_tails.pop(finished_req_id, None)
            if self.retention_config is not None:
                if self._session_generations.pop(finished_req_id, None) is not None:
                    self._submit_session_command(
                        {"action": "finish", "request": finished_req_id}
                    )
                self._session_candidate_jobs = {
                    job
                    for job in self._session_candidate_jobs
                    if job[0] != finished_req_id
                }

        preempted_ids = scheduler_output.preempted_req_ids or set()
        for req_id in preempted_ids:
            entry = self._unfinished_requests.get(req_id)
            if entry is not None and entry[0].status != RequestStatus.PREEMPTED:
                continue  # Already re-admitted; the state is the new attempt's.
            self.client.discard(req_id)
            self._release_proposed_read(self.load_specs.pop(req_id, None))
            self._request_trackers.pop(req_id, None)
            self._unfinished_requests.pop(req_id, None)
            self._consumed_tails.pop(req_id, None)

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
                session_id=request_real.session_id if self.retention_config else None,
                session_generation=(
                    self._session_generations.get(request.req_id)
                    if self.retention_config
                    else None
                ),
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
                    prefill_end_tokens=(
                        len(unfinished_req.all_token_ids)
                        if self.retention_config
                        else 0
                    ),
                    session_id=(
                        unfinished_req.session_id if self.retention_config else None
                    ),
                    session_generation=(
                        self._session_generations.get(request_id)
                        if self.retention_config
                        else None
                    ),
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
                    if self.load_async:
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
            if self._drop_consumed_tails:
                self._note_consumed_tails(meta.requests)
                self._attach_consumed_tail_removals(meta.requests)
        if self.retention_config is not None:
            for req_id in scheduler_output.finished_req_ids:
                if unused := self._prepared_session_checkpoints.pop(req_id, None):
                    self._submit_session_command(
                        {"action": "abandon", "checkpoint": unused[0]}
                    )
            self._settle_session_checkpoints()
        return meta

    def _note_consumed_tails(self, requests: list[ReqMeta]) -> None:
        """Record the partial-tail keys each issued load supersedes.

        These are the tails the load reads, or with `_keep_loaded_tail` the
        older tails stored along the prompt, so that the latest two tails of a
        conversation stay for prompts that branch back one turn.

        A key at an LCM-aligned boundary ends a full page that longer prefixes
        share, so only keys at a non-aligned boundary are recorded.
        """
        coord = self._store_coord
        assert coord is not None
        lcm_block_size = coord.lcm_block_size
        for req_meta in requests:
            if req_meta.load_spec is None:
                continue
            boundaries = (
                req_meta.load_spec.older_tail_boundaries
                if self._keep_loaded_tail
                else req_meta.load_spec.tail_key_boundaries
            )
            tails = [
                (boundary.group_id, boundary.num_tokens)
                for boundary in boundaries
                if boundary.num_tokens % lcm_block_size
            ]
            if not tails:
                continue
            self._consumed_tails[req_meta.req_id] = tails
            self._consumed_tails.move_to_end(req_meta.req_id)
            if len(self._consumed_tails) > _MAX_CONSUMED_TAIL_REQS:
                self._consumed_tails.popitem(last=False)

    def _attach_consumed_tail_removals(self, requests: list[ReqMeta]) -> None:
        """Hand each consumed tail to the store job that supersedes it.

        That is the request's first job whose boundary puts store a non-aligned,
        non-Mamba tail; it removes the consumed tails that end before it.
        """
        if not self._consumed_tails:
            return
        coord = self._store_coord
        assert coord is not None
        lcm_block_size = coord.lcm_block_size
        margins = coord.eagle_proof_margin_by_group
        for req_meta in requests:
            consumed = self._consumed_tails.get(req_meta.req_id)
            if consumed is None or not req_meta.can_save:
                continue
            # Attention tail puts end at the checkpoint plus the group's EAGLE
            # proof margin; compare with the checkpoint itself, so a repeat of
            # the same prompt keeps the checkpoint it loaded.
            new_tail = max(
                (
                    put.num_tokens - margins.get(put.group_id, 0)
                    for put in req_meta.boundary_puts or ()
                    if put.group_id not in self._boundary_state_group_ids
                    and put.num_tokens % lcm_block_size
                ),
                default=0,
            )
            if new_tail <= 0:
                continue
            del self._consumed_tails[req_meta.req_id]
            superseded = [(g, b) for g, b in consumed if b < new_tail]
            if superseded:
                req_meta.remove_tail_keys = superseded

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
        pool = self._gpu_block_pool
        coord = self._store_coord
        assert coord is not None
        block_sizes = [g.kv_cache_spec.block_size for g in coord.kv_cache_groups]
        for req_meta in requests:
            if not req_meta.can_save:
                continue
            self._prepare_session_checkpoint(req_meta)
            assert pool is not None, (
                "GPU block pool must be bound before any store job is emitted"
            )
            if req_meta.store_job_id is not None:
                assert req_meta.store_job_id in self._pinned_saves
                continue
            if tail := _partial_tail_non_mamba_puts(coord, req_meta, block_sizes):
                req_meta.boundary_puts = [*tail, *(req_meta.boundary_puts or [])]
            if self.enable_kv_events and coord.num_hash_lookahead_tokens:
                request, _ = self._unfinished_requests[req_meta.req_id]
                req_meta.num_hash_lookahead_tokens = coord.num_hash_lookahead_tokens
                req_meta.token_ids = list(
                    request.all_token_ids[
                        req_meta.token_ids_start : req_meta.token_len_chunk
                        + coord.num_hash_lookahead_tokens
                    ]
                )
            req_meta.store_job_id = store_job_id = self._next_store_job_id
            self._next_store_job_id += 1
            block_ids = [put.block_id for put in req_meta.boundary_puts or []]
            assert NULL_BLOCK_ID not in block_ids, (
                "A null block cannot back a boundary put"
            )
            if req_meta.token_len_chunk:
                # Each rank may retry from an earlier successful save offset.
                block_ids.extend(
                    block_id
                    for group_id, group in enumerate(req_meta.block_ids)
                    if group_id not in self._boundary_state_group_ids
                    for block_id in group
                    if block_id != NULL_BLOCK_ID
                )
            # An aligned boundary block may also be present in the request's
            # block table. Take and release exactly one reference per block.
            block_ids = list(dict.fromkeys(block_ids))
            assert NULL_BLOCK_ID not in block_ids
            if not block_ids:
                continue
            self._pinned_saves[store_job_id] = (block_ids, self._num_workers)
            self._reference_session_save(req_meta, store_job_id)
            pool.touch([pool.blocks[block_id] for block_id in block_ids])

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

    def _reference_session_save(self, meta: ReqMeta, job: int) -> None:
        if self.retention_config is not None and meta.session_id:
            self._session_save_owners[job] = meta.req_id
            self._session_save_jobs.setdefault(meta.req_id, set()).add(job)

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
            session_id=request.session_id if self.retention_config else None,
            session_generation=(
                self._session_generations.get(request.request_id)
                if self.retention_config
                else None
            ),
        )
        coord = self._store_coord
        assert coord is not None
        req_meta.boundary_puts = [
            *_partial_tail_non_mamba_puts(
                coord,
                req_meta,
                [g.kv_cache_spec.block_size for g in coord.kv_cache_groups],
            ),
            *mamba_puts,
        ]
        self._prepare_session_checkpoint(req_meta)
        pinned_block_ids = list(
            dict.fromkeys(put.block_id for put in req_meta.boundary_puts)
        )

        pool = self._gpu_block_pool
        assert pool is not None, (
            "GPU block pool must be bound before a finish-time handoff"
        )
        assert request.request_id not in self._finished_partial_tail_metas
        store_job_id = self._next_store_job_id
        self._next_store_job_id += 1
        self._pinned_saves[store_job_id] = (pinned_block_ids, self._num_workers)
        self._reference_session_save(req_meta, store_job_id)
        pool.touch([pool.blocks[block_id] for block_id in pinned_block_ids])

        req_meta.store_job_id = store_job_id
        if self._drop_consumed_tails:
            # The request's bookkeeping is dropped before this job is emitted.
            self._attach_consumed_tail_removals([req_meta])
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
                    session_id=tracker.session_id,
                    session_generation=tracker.session_generation,
                )
            )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        """Handle Store receives and release references to completed saves."""
        completed = self._pending_async_store_loads.intersection(
            connector_output.finished_recving or ()
        )
        self._pending_async_store_loads.difference_update(completed)
        for req_id in completed.intersection(connector_output.failed_recving):
            # The engine's existing failure policy frees the invalid allocation
            # before recomputing. Do not offer the same Store hit on reschedule.
            # Leave local prefix caching and all other connectors untouched.
            self._bypass_store_reads.add(req_id)
            logger.warning(
                "Mooncake Store async KV load failed; bypassing shared KV reads "
                "for request_id=%s on reschedule",
                req_id,
            )

        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeStoreWorkerMetadata):
            return
        if self.retention_config is not None:
            for checkpoint, ranks in meta.checkpoint_results.items():
                if pending := self._session_candidates.get(checkpoint):
                    for rank, success in ranks.items():
                        pending.ranks[rank] = pending.ranks.get(rank, True) and success
            for reader, ranks in meta.completed_reads.items():
                done = self._session_read_ranks.setdefault(reader, set())
                done.update(ranks)
                if done == set(range(self._num_workers)):
                    self._submit_session_command(
                        {"action": "release_reader", "reader": reader}
                    )
                    del self._session_read_ranks[reader]
        pool = self._gpu_block_pool
        assert pool is not None
        for store_job_id, count in meta.completed_saves.items():
            pinned = self._pinned_saves.get(store_job_id)
            if pinned is None:
                # The job referenced no blocks, so nothing was recorded for it.
                continue
            block_ids, remaining = pinned
            remaining -= count
            if remaining > 0:
                self._pinned_saves[store_job_id] = (block_ids, remaining)
                continue
            assert remaining == 0, (
                f"store job {store_job_id} reported by too many ranks"
            )
            del self._pinned_saves[store_job_id]
            if (
                self.retention_config is not None
                and (owner := self._session_save_owners.pop(store_job_id, None))
                is not None
            ):
                jobs = self._session_save_jobs[owner]
                jobs.remove(store_job_id)
                if not jobs:
                    del self._session_save_jobs[owner]
            # Tail-first, as elsewhere, so the shared prefix is evicted last.
            pool.free_blocks(pool.blocks[bid] for bid in reversed(block_ids))
        if self.retention_config is not None:
            self._settle_session_checkpoints()

    def has_pending_push_work(self) -> bool:
        """Keep the engine stepping while any store job still holds block refs.

        Completions only reach the scheduler as worker metadata on a step, so an
        engine that quiesced with jobs in flight would leave those references
        held indefinitely. Nothing else keeps it alive now that a finishing
        request no longer defers its own free.
        """
        return bool(self._pinned_saves) or (
            self.retention_config is not None
            and bool(
                self._session_candidates
                or self._session_commands
                or self._session_admissions
                or self._prepared_session_checkpoints
            )
        )

    def _release_proposed_read(self, spec: LoadSpec | None) -> None:
        if spec is not None and spec.read_handle:
            self._submit_session_command(
                {"action": "release_reader", "reader": spec.read_handle}
            )
            spec.read_handle = None

    def _prepare_session_checkpoint(self, meta: ReqMeta) -> None:
        if self.retention_config is None or meta.checkpoint_id is not None:
            return
        coord = self._store_coord
        assert coord is not None
        boundary = get_mamba_prefill_checkpoint_position(
            meta.prefill_end_tokens or 0, self._hash_block_size, coord.use_eagle
        )
        puts = meta.boundary_puts or []
        keep = [p for p in puts if p.group_id not in self._boundary_state_group_ids]
        states = [
            p
            for p in puts
            if p.group_id in self._boundary_state_group_ids and p.num_tokens == boundary
        ]
        meta.boundary_puts = keep
        if not meta.session_id or meta.session_generation is None:
            if not self._warned_missing_session:
                logger.warning(
                    "session_latest: requests without session_id skip Mamba persistence"
                )
                self._warned_missing_session = True
            return
        if {p.group_id for p in states} != self._boundary_state_group_ids:
            return
        digest = bytes(meta.block_hashes[boundary // self._hash_block_size - 1])
        job = (meta.req_id, meta.session_generation, digest)
        if job in self._session_candidate_jobs:
            return
        prepared = self._prepared_session_checkpoints.pop(meta.req_id, None)
        if prepared is not None and prepared[1:] == (boundary, digest.hex()):
            meta.checkpoint_id = prepared[0]
        else:
            if prepared is not None:
                self._submit_session_command(
                    {"action": "abandon", "checkpoint": prepared[0]}
                )
            result = self.client.session_command(
                {
                    "action": "prepare",
                    "request": meta.req_id,
                    "generation": meta.session_generation,
                    "boundary": boundary,
                    "hash": digest.hex(),
                }
            )
            meta.checkpoint_id = result["checkpoint"]
        meta.boundary_puts = [*keep, *states]
        self._session_candidate_jobs.add(job)
        self._session_candidates[meta.checkpoint_id] = _PendingSessionCheckpoint(
            meta.req_id, meta.prefill_end_tokens or 0, list(meta.block_hashes)
        )

    def _admit_session(self, request: Request) -> bool:
        if request.request_id in self._session_generations:
            return True
        if request.request_id not in self._session_admissions:
            coord = self._store_coord
            assert coord is not None
            boundary = get_mamba_prefill_checkpoint_position(
                request.num_tokens, self._hash_block_size, coord.use_eagle
            )
            digest = (
                bytes(request.block_hashes[boundary // self._hash_block_size - 1]).hex()
                if boundary > 0
                else ""
            )
            command = {
                "action": "begin_prepare",
                "session": request.session_id,
                "request": request.request_id,
                "boundary": boundary,
                "hash": digest,
            }
            self._session_admissions[request.request_id] = _PendingSessionAdmission(
                boundary,
                digest,
                self.client.submit_session_command(command),
                command,
            )
        self._poll_session_admissions()
        return request.request_id in self._session_generations

    def _poll_session_admissions(self) -> None:
        for req_id, pending in list(self._session_admissions.items()):
            if not pending.future.done():
                continue
            result = pending.future.result()
            if result.get("retry") and req_id not in self._cancelled_session_admissions:
                pending.future = self.client.submit_session_command(pending.command)
                continue
            del self._session_admissions[req_id]
            if req_id in self._cancelled_session_admissions:
                self._cancelled_session_admissions.remove(req_id)
                if checkpoint := result.get("checkpoint"):
                    self._submit_session_command(
                        {"action": "abandon", "checkpoint": checkpoint}
                    )
                self._submit_session_command({"action": "finish", "request": req_id})
            else:
                self._session_generations[req_id] = result["generation"]
                if checkpoint := result.get("checkpoint"):
                    self._prepared_session_checkpoints[req_id] = (
                        checkpoint,
                        pending.boundary,
                        pending.digest,
                    )

    def _settle_session_checkpoints(self) -> None:
        for checkpoint, pending in list(self._session_candidates.items()):
            if (
                set(pending.ranks) != set(range(self._num_workers))
                or time.monotonic() < pending.retry_at
                or pending.request in self._session_save_jobs
                or (
                    pending.wait_for_request_end
                    and pending.request in self._session_generations
                )
            ):
                continue
            try:
                if pending.future is None:
                    pending.action = pending.action or (
                        "commit" if all(pending.ranks.values()) else "abandon"
                    )
                    pending.future = self.client.submit_session_command(
                        {
                            "action": pending.action,
                            "checkpoint": checkpoint,
                            "num_tokens": pending.num_tokens,
                        },
                        pending.hashes,
                    )
                if not pending.future.done():
                    continue
                result = pending.future.result()
                pending.future = None
                if pending.action == "abandon" or result["committed"]:
                    del self._session_candidates[checkpoint]
                elif pending.request in self._session_generations:
                    # A later step can still publish the Attention proof tail.
                    pending.action = None
                    pending.wait_for_request_end = True
                else:
                    pending.action = "abandon"
                    pending.future = self.client.submit_session_command(
                        {"action": "abandon", "checkpoint": checkpoint}
                    )
                    if pending.future.done():
                        pending.future.result()
                        del self._session_candidates[checkpoint]
            except Exception:
                pending.future = None
                pending.retry_at = time.monotonic() + 1
                logger.exception("Session checkpoint commit deferred")

    def _submit_session_command(self, command: dict[str, Any]) -> None:
        self._session_commands.append(
            _PendingSessionCommand(command, self.client.submit_session_command(command))
        )
        self._poll_session_commands()

    def _poll_session_commands(self) -> None:
        for pending in list(self._session_commands):
            if not pending.future.done() or time.monotonic() < pending.retry_at:
                continue
            try:
                pending.future.result()
                self._session_commands.remove(pending)
            except Exception:
                pending.future = self.client.submit_session_command(pending.command)
                pending.retry_at = time.monotonic() + 1
                logger.exception("Session ownership cleanup deferred")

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
                if self.retention_config is not None:
                    self._session_generations.clear()
                    self._session_candidates.clear()
                    self._session_candidate_jobs.clear()
                    self._session_save_owners.clear()
                    self._session_save_jobs.clear()
                    self._session_read_ranks.clear()
                    self._session_commands.clear()
                    self._session_admissions.clear()
                    self._cancelled_session_admissions.clear()
                    self._prepared_session_checkpoints.clear()
                logger.info("Mooncake store reset via remove_all succeeded.")
            else:
                logger.warning("Mooncake store reset returned NACK from worker.")
            return ok
        except Exception as e:
            logger.error("Mooncake reset_store RPC failed: %s", e)
            return False
