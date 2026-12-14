# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import copy

import pytest

from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.worker.gpu.kv_connector import TransferResultsBuffer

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
