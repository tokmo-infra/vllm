# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
import time
from collections import deque
from collections.abc import Callable
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.logger import init_logger
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)

# Minimum time between polls for finished transfers.
_POLL_INTERVAL_S = 0.0004
# Stop polling once no step has run for this long: the engine is idle or paused.
_POLL_ACTIVE_WINDOW_S = 1.0


def _merge_transfer_results(dst: KVConnectorOutput, src: KVConnectorOutput) -> None:
    if src.finished_sending:
        dst.finished_sending = src.finished_sending | (dst.finished_sending or set())
    if src.finished_recving:
        dst.finished_recving = src.finished_recving | (dst.finished_recving or set())
    dst.failed_recving |= src.failed_recving
    dst.invalid_block_ids |= src.invalid_block_ids
    if (src_meta := src.kv_connector_worker_meta) is not None:
        dst_meta = dst.kv_connector_worker_meta
        dst.kv_connector_worker_meta = (
            src_meta if dst_meta is None else dst_meta.aggregate(src_meta)
        )


class TransferResultsBuffer:
    """Pass each completion and its errors to one eligible output in step order."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: deque[tuple[int, KVConnectorOutput]] = deque()
        self._reserved = 0
        self._taken = 0

    def reserve(self) -> int:
        with self._lock:
            self._reserved += 1
            return self._reserved

    def hold(self, results: KVConnectorOutput, *, sync: bool) -> None:
        if results.is_empty():
            return
        with self._lock:
            # A synchronous load's failure cannot be attached to an older
            # in-flight step. Do not let later completions overtake it.
            first = self._held[-1][0] if self._held else 0
            if sync:
                first = self._reserved
            if self._held and self._held[-1][0] == first:
                _merge_transfer_results(self._held[-1][1], results)
            else:
                self._held.append((first, results))

    def take(self, output: ModelRunnerOutput, taker: int | None) -> None:
        with self._lock:
            if taker is not None:
                self._taken = taker
            elif self._taken < self._reserved:
                # A no-forward output defers to earlier pending GPU work.
                return
            else:
                taker = self._reserved
            while self._held and self._held[0][0] <= taker:
                _, held = self._held.popleft()
                if output.kv_connector_output is None:
                    output.kv_connector_output = held
                else:
                    _merge_transfer_results(output.kv_connector_output, held)


class KVConnector:
    """KVConnector interface used by GPUModelRunner."""

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        pass

    def finish_forward(self) -> None:
        pass

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        return None

    def finalize_step(self) -> None:
        pass

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        return EMPTY_MODEL_RUNNER_OUTPUT

    def next_poll_time(self) -> float | None:
        """When poll() is next due (time.monotonic()), or None if not needed."""
        return None

    def poll(self) -> None:
        pass

    def transfer_results_taker(
        self,
    ) -> Callable[[ModelRunnerOutput], None] | None:
        """For an output whose step's GPU work is pending: a function that
        adds held transfer results to it once that work is done. Thread-safe."""
        return None

    def set_disabled(self, disabled: bool) -> None:
        pass

    def reset_capture_state(self) -> None:
        pass


class ActiveKVConnector(KVConnector):
    def __init__(
        self, vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
    ):
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        # Register kv caches with KV Connector if applicable.
        self.kv_connector.register_kv_caches(kv_caches_dict)
        self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)

        self._pending_load_kwargs: dict[str, Any] | None = None
        self._disabled = False

        # This backport is opt-in for the experimental branch.
        transfer = vllm_config.kv_transfer_config
        requested = (
            transfer is not None
            and transfer.get_from_extra_config("enable_transfer_polling", False) is True
        )
        self._polls = (
            requested
            and self.kv_connector.supports_transfer_polling
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and (
                vllm_config.model_config is None
                or vllm_config.model_config.runner_type != "pooling"
            )
        )
        if requested:
            logger.info("KV transfer polling active=%s", self._polls)
        self._buffer = TransferResultsBuffer()
        self._has_sync_loads = False
        # From an output's take until the next post_forward(), which finds the
        # same results, polls would only contend with sending that output.
        self._polls_paused = False
        # Raised by the next post_forward(); polls have no RPC to fail.
        self._poll_error: Exception | None = None
        self._has_pending_transfers = False
        self._model_thread = threading.get_ident()
        self._last_step_time = 0.0
        self._next_poll_time = 0.0

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._disabled:
            return

        if self._polls:
            self._has_pending_transfers = scheduler_output.has_pending_kv_transfers
            self._model_thread = threading.get_ident()
            self._last_step_time = time.monotonic()
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = self._build_load_kwargs(
            scheduler_output, input_batch, attn_metadata
        )

        self._has_sync_loads = scheduler_output.has_sync_kv_loads
        if self._has_sync_loads:
            # Leave the loads' failures to this step's post_forward().
            self._polls_paused = True
            # Sync loads need to run before this step's forward.
            self._start_load_kv()
        # Otherwise start the async load after forward to keep submission
        # off the critical path.

    @staticmethod
    def _build_load_kwargs(
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None",
        attn_metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Keyword args for the connector's start_load_kv()."""
        if input_batch is None:
            # No forward this step.
            return {}
        load_kwargs: dict[str, Any] = dict(
            scheduler_output=scheduler_output,
            request_state_indices=input_batch.idx_mapping,
            request_ids=input_batch.req_ids,
            num_tokens=input_batch.num_tokens,
        )
        if attn_metadata is not None:
            load_kwargs["attn_metadata"] = attn_metadata
        return load_kwargs

    def _start_load_kv(self) -> None:
        load_kwargs = self._pending_load_kwargs
        assert load_kwargs is not None
        self._pending_load_kwargs = None
        # TODO: sort out KV Connectors' use of forward_context
        if is_forward_context_available():
            self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)
        else:
            with set_forward_context(None, self.vllm_config):
                self.kv_connector.start_load_kv(get_forward_context(), **load_kwargs)

    def finish_forward(self) -> None:
        if not self._disabled:
            self.kv_connector.finish_forward()

    def reset_capture_state(self) -> None:
        self.kv_connector.reset_capture_state()

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        if self._disabled:
            return None

        if self._pending_load_kwargs is not None:
            self._start_load_kv()

        self._polls_paused = False
        if self._poll_error is not None:
            error, self._poll_error = self._poll_error, None
            raise error
        if not defer_finalize:
            self.kv_connector.wait_for_save()
        output = self._get_transfer_results(finished_req_ids)
        output.kv_connector_worker_meta = (
            self.kv_connector.build_connector_worker_meta()
        )
        if self._polls:
            self._buffer.hold(output, sync=self._has_sync_loads)
            output = KVConnectorOutput()
        output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
        output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
        if not defer_finalize:
            self.kv_connector.clear_connector_metadata()
        return output

    def finalize_step(self) -> None:
        if self._disabled:
            return
        self.kv_connector.wait_for_save()
        self.kv_connector.clear_connector_metadata()

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT

        self.pre_forward(scheduler_output)
        self.finish_forward()
        finished_req_ids = scheduler_output.finished_req_ids
        kv_connector_output = self.post_forward(finished_req_ids)
        output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
        if self._polls:
            if output is EMPTY_MODEL_RUNNER_OUTPUT:
                output = copy(output)
            self._buffer.take(output, None)
        return output

    def next_poll_time(self) -> float | None:
        if (
            (not self._polls or self._disabled or not self._has_pending_transfers)
            or (self._polls_paused or self._poll_error is not None)
            or time.monotonic() - self._last_step_time > _POLL_ACTIVE_WINDOW_S
        ):
            return None
        return self._next_poll_time

    def poll(self) -> None:
        try:
            with torch.inference_mode():
                results = self._get_transfer_results(None)
                if not results.is_empty():
                    # Metadata may also record these completions; the scheduler
                    # needs both in the same output.
                    results.kv_connector_worker_meta = (
                        self.kv_connector.build_connector_worker_meta()
                    )
        except Exception as e:
            logger.exception("Polling for finished KV transfers failed")
            self._poll_error = e
            return
        finally:
            # From the end of a poll, so that slow polls don't run back to back.
            self._next_poll_time = time.monotonic() + _POLL_INTERVAL_S
        self._buffer.hold(results, sync=self._has_sync_loads)

    def _get_transfer_results(
        self, finished_req_ids: set[str] | None
    ) -> KVConnectorOutput:
        results = (
            self.kv_connector.poll_transfer_results()
            if finished_req_ids is None
            else self.kv_connector.get_transfer_results(finished_req_ids)
        )
        return KVConnectorOutput(
            finished_sending=results.finished_sending or None,
            finished_recving=results.finished_recving or None,
            failed_recving=results.failed_recving,
            invalid_block_ids=self.kv_connector.get_block_ids_with_load_errors(),
        )

    def transfer_results_taker(self) -> Callable[[ModelRunnerOutput], None] | None:
        if not self._polls or self._disabled:
            return None
        return partial(self._take_transfer_results, taker=self._buffer.reserve())

    def _take_transfer_results(self, output: ModelRunnerOutput, taker: int) -> None:
        if (
            threading.get_ident() == self._model_thread
            and self.next_poll_time() is not None
        ):
            self.poll()
        self._polls_paused = True
        self._buffer.take(output, taker)

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.
        kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
        self._disabled = disabled


NO_OP_KV_CONNECTOR = KVConnector()


def get_kv_connector(
    vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
) -> KVConnector:
    if not has_kv_transfer_group():
        # No-op connector.
        return NO_OP_KV_CONNECTOR

    return ActiveKVConnector(vllm_config, kv_caches_dict)
