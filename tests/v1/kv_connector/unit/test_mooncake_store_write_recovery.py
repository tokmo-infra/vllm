# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _make_event_store_req,
    _make_store_req,
    _make_store_sending_thread,
    _run_store_req,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import BoundaryPut
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.metrics import (
    MooncakeStoreConnectorStats,
)

pytestmark = pytest.mark.cpu_test


class _Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    perf_counter = monotonic

    def sleep(self, delay):
        self.now += delay


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(worker, "time", clock)
    return clock


@pytest.fixture
def store():
    store = Mock()
    store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
    return store


def test_retry_tracks_eviction_and_preserves_filtered_groups(store, clock):
    config = Mock(group_ids=[])
    stats = MooncakeStoreConnectorStats()
    thread = _make_store_sending_thread(
        store,
        replicate_config=config,
        enable_group_semantics=True,
        supports_group_ids=True,
        enable_kv_event=True,
        record_operation=stats.record_operation,
    )
    calls = []
    put_times = []
    store.batch_is_exist.side_effect = [[0, 1, 0, 0]]

    def put(keys, addrs, sizes, config):
        put_times.append(clock.now)
        calls.append(list(zip(keys, addrs, sizes, config.group_ids, strict=True)))
        if len(calls) == 1:
            return [-200, 256, -200]
        if clock.now < 0.413:
            clock.sleep(0.040)
            return [0, -200]
        return [256]

    store.batch_put_from_multi_buffers.side_effect = put
    req = _make_event_store_req(64)
    _run_store_req(thread, req)

    first, second, third = calls
    assert second == [first[0], first[2]]
    assert third == [first[2]]
    assert config.group_ids == [row[3] for row in first]
    assert put_times == pytest.approx([0, 0.150, 0.550])
    assert [e.token_ids for e in thread.get_kv_events()] == [
        list(range(i, i + 16)) for i in (0, 32, 48)
    ]
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    assert stats.reduce()["save_put_failed_keys"] == 2
    assert [
        (row["num_keys"], row["num_bytes"], row["num_failed_keys"])
        for row in stats.data["save_put_retry"]
    ] == [(2, 512, 1), (1, 256, 0)]


def test_mixed_errors_keep_checkpoint_and_only_emit_recovered_blocks(store, clock):
    thread = _make_store_sending_thread(
        store, replicate_config=object(), enable_kv_event=True
    )
    store.batch_put_from_multi_buffers.side_effect = [[-200, -900], [0], [256]]
    store.batch_is_exist.side_effect = [[0, 0], [1, 0]]
    _run_store_req(thread, _make_event_store_req(32))
    assert [e.token_ids for e in thread.get_kv_events()] == [list(range(16))]
    _run_store_req(thread, _make_event_store_req(32, 32))
    assert [e.token_ids for e in thread.get_kv_events()] == [list(range(16, 32))]
    original, retry, later = store.batch_put_from_multi_buffers.call_args_list
    assert retry.args[0] == original.args[0][:1]
    assert later.args[0] == original.args[0][1:]


def test_boundary_recovery_allows_normal_save_and_advances_checkpoint(store, clock):
    thread = _make_store_sending_thread(store, replicate_config=object())
    store.batch_put_from_multi_buffers.side_effect = [[-200], [0], [0]]
    req = _make_event_store_req(32)
    req.token_len_chunk = 16
    req.boundary_puts = [BoundaryPut(0, 2, 32)]
    _run_store_req(thread, req)
    _run_store_req(thread, _make_event_store_req(16))
    boundary, retry, normal = store.batch_put_from_multi_buffers.call_args_list
    assert retry == boundary
    assert normal.args[0] != boundary.args[0]
    assert store.batch_is_exist.call_count == 2


@pytest.mark.parametrize(
    "reply", [[], [True], [None], bytes(1), RuntimeError("store down")]
)
def test_bad_retry_preserves_pressure_groups_and_job_completion(store, clock, reply):
    config = Mock(group_ids=[])
    thread = _make_store_sending_thread(
        store,
        replicate_config=config,
        enable_group_semantics=True,
        supports_group_ids=True,
    )
    store.batch_put_from_multi_buffers.side_effect = [[0, -200], reply]
    req = _make_event_store_req(32)
    _run_store_req(thread, req)
    assert len(config.group_ids) == 2
    assert thread.take_completed_saves() == {req.store_job_id: 1}
    _run_store_req(thread, _make_event_store_req(32))
    assert store.batch_is_exist.call_count == 1
    assert store.batch_put_from_multi_buffers.call_count == 2


def test_pressure_shares_cooldown_and_probes_without_new_requests(store, clock):
    thread = _make_store_sending_thread(store, replicate_config=object())
    store.batch_put_from_multi_buffers.side_effect = [[-200]] * 4 + [[0], [0, 0]]
    _run_store_req(thread, _make_event_store_req(16))
    assert clock.now == pytest.approx(0.550)
    other = _make_event_store_req(16)
    other.req_id = "other"
    _run_store_req(thread, other)
    _run_store_req(thread, _make_event_store_req(16))
    assert store.batch_put_from_multi_buffers.call_count == 4
    clock.sleep(1.0)
    _run_store_req(thread, _make_event_store_req(16))
    _run_store_req(thread, _make_store_req("other", [b"a0", b"a1"]))
    assert store.batch_put_from_multi_buffers.call_count == 6


def test_slow_retry_exhausts_window(store, clock):
    thread = _make_store_sending_thread(store, replicate_config=object())

    def stalled_put(*args):
        clock.sleep(1.0)
        return [-200]

    store.batch_put_from_multi_buffers.side_effect = stalled_put
    _run_store_req(thread, _make_event_store_req(16))
    assert store.batch_put_from_multi_buffers.call_count == 2
    assert clock.now == pytest.approx(2.150)


def test_preemption_during_wait_cannot_retry_or_gate_reused_id(store, clock):
    thread = _make_store_sending_thread(store, replicate_config=object())
    store.batch_put_from_multi_buffers.side_effect = [[-200], [-200], [0]]
    old = _make_event_store_req(16)
    resumed = _make_event_store_req(16)
    old.store_job_id = 1
    resumed.store_job_id = 2

    def preempt_on_second_wait(delay):
        clock.now += delay
        if clock.now > 0.5:
            thread.delete_finished_stored_request(old.req_id)
            thread.add_request(resumed)

    clock.sleep = preempt_on_second_wait
    _run_store_req(thread, old)
    assert thread.take_completed_saves() == {1: 1}
    assert store.batch_put_from_multi_buffers.call_count == 2
    thread._handle_request(thread.request_queue.get_nowait())
    assert thread.take_completed_saves() == {2: 1}
    assert store.batch_put_from_multi_buffers.call_count == 3
