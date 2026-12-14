# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import copy

import pytest

from vllm.config import DeviceConfig, KVTransferConfig, SchedulerConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ExampleConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_transfer_state import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.worker.gpu.kv_connector import TransferResultsBuffer, get_kv_connector

pytestmark = pytest.mark.cpu_test


def test_async_results_merge_once_and_preserve_errors():
    buf = TransferResultsBuffer()
    first = buf.reserve()
    later = buf.reserve()
    buf.hold(KVConnectorOutput(finished_recving={"a"}), sync=False)
    buf.hold(
        KVConnectorOutput(
            finished_sending={"s"},
            finished_recving={"b"},
            failed_recving={"b"},
            invalid_block_ids={7},
        ),
        sync=False,
    )
    empty = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    buf.take(empty, None)
    assert empty.kv_connector_output is None
    dst = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    dst.kv_connector_output = KVConnectorOutput(finished_sending={"prior"})
    buf.take(dst, first)
    result = dst.kv_connector_output
    assert result.finished_recving == {"a", "b"}
    assert result.finished_sending == {"s", "prior"}
    assert result.failed_recving == {"b"}
    assert result.invalid_block_ids == {7}
    buf.take(empty, later)
    assert empty.kv_connector_output is None


def test_sync_results_cannot_overtake_their_step():
    buf = TransferResultsBuffer()
    first, second = buf.reserve(), buf.reserve()
    buf.hold(KVConnectorOutput(finished_sending={"early"}), sync=False)
    buf.hold(KVConnectorOutput(invalid_block_ids={42}), sync=True)
    buf.hold(KVConnectorOutput(finished_recving={"late"}), sync=False)
    dst = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    buf.take(dst, first)
    assert dst.kv_connector_output is not None
    assert dst.kv_connector_output.finished_sending == {"early"}
    assert not dst.kv_connector_output.invalid_block_ids
    other = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    buf.take(other, second)
    assert other.kv_connector_output is not None
    assert other.kv_connector_output.invalid_block_ids == {42}
    assert other.kv_connector_output.finished_recving == {"late"}


def test_no_forward_drains_only_without_pending_gpu_output():
    buf = TransferResultsBuffer()
    buf.hold(KVConnectorOutput(finished_recving={"a"}), sync=False)
    dst = copy(EMPTY_MODEL_RUNNER_OUTPUT)
    buf.take(dst, None)
    assert dst.kv_connector_output is not None
    assert dst.kv_connector_output.finished_recving == {"a"}
    assert EMPTY_MODEL_RUNNER_OUTPUT.kv_connector_output is None


class PollableExampleConnector(ExampleConnector):
    """An example connector that publishes a completion between steps."""

    completion: KVConnectorTransferResults | None = None

    @property
    def supports_transfer_polling(self) -> bool:
        return True

    def poll_transfer_results(self) -> KVConnectorTransferResults:
        result, self.completion = self.completion, None
        return result or KVConnectorTransferResults()


@pytest.mark.parametrize(
    "enabled,capable", [(True, True), (False, True), (True, False)]
)
def test_multi_polling(dist_init, enabled, capable):
    def spec(supports_poll):
        return dict(
            kv_connector="PollableExampleConnector"
            if supports_poll
            else "ExampleConnector",
            kv_role="kv_both",
            kv_connector_module_path=__name__,
        )

    cfg = VllmConfig(
        device_config=DeviceConfig("cpu"),
        scheduler_config=SchedulerConfig(
            max_model_len=512,
            is_encoder_decoder=False,
            disable_hybrid_kv_cache_manager=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "enable_transfer_polling": enabled,
                "connectors": [spec(True), spec(capable)],
            },
        ),
    )
    cache = KVCacheConfig(num_blocks=4, kv_cache_groups=[], kv_cache_tensors=[])
    try:
        ensure_kv_transfer_initialized(cfg, cache)
        conn = get_kv_connector(cfg, {})
        assert conn.next_poll_time() is None
        step = SchedulerOutput.make_empty()
        step.kv_connector_metadata = MultiKVConnectorMetadata(
            metadata=(ExampleConnectorMetadata(), ExampleConnectorMetadata()),
            extra_async_saves={"sent": 1},
        )
        step.has_pending_kv_transfers = True
        conn.pre_forward(step)
        take = conn.transfer_results_taker()
        out = copy(EMPTY_MODEL_RUNNER_OUTPUT)
        out.kv_connector_output = conn.post_forward(set())
        assert out.kv_connector_output is not None
        assert out.kv_connector_output.is_empty()
        if not (enabled and capable):
            assert take is None and conn.next_poll_time() is None
            return

        assert take is not None and conn.next_poll_time() is not None
        group = get_kv_transfer_group()
        assert isinstance(group, MultiConnector)
        sender, store = group.sub_connectors
        assert isinstance(sender, PollableExampleConnector)
        assert isinstance(store, PollableExampleConnector)
        sender.completion = KVConnectorTransferResults(finished_sending={"sent"})
        conn.poll()
        store.completion = KVConnectorTransferResults(
            finished_sending={"sent"},
            finished_recving={"recv"},
            failed_recving={"recv"},
        )
        conn.poll()
        take(out)
        assert out.kv_connector_output.finished_recving == {"recv"}
        assert out.kv_connector_output.finished_sending == {"sent"}
        assert out.kv_connector_output.failed_recving == {"recv"}
        assert conn.next_poll_time() is None
    finally:
        ensure_kv_transfer_shutdown()
