# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.v1.core.utils import create_requests
from vllm.v1.core.sched.lookup_admission import LookupAdmission
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.metrics.stats import KV_FETCH_COMPLETED_WAITING, KV_FETCH_IN_PROGRESS
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def test_ready_window_preserves_oldest_and_orders_hits_by_expiration():
    items = create_requests(num_requests=7)
    queue = FCFSRequestQueue(items)
    admission = LookupAdmission(window=6, margin_s=1, stats_interval_s=0)
    deadlines = dict(zip(items, [None, None, 5.0, 5.9, 5.2, 7.1, 5.1]))
    admission.promote(queue, lambda req, _: deadlines[req], 5.0)
    assert list(queue) == [items[i] for i in (0, 4, 3, 1, 2, 5, 6)]
    # An expiring hit must not repeatedly displace the oldest survivor.
    assert queue.pop_request() is items[0]
    admission.promote(queue, lambda req, _: deadlines[req], 5.05)
    assert queue.peek_request() is items[1]
    assert set(queue) == set(items[1:])


@pytest.mark.parametrize("blocked", [True, False])
def test_ready_window_stops_at_blocked_or_started_request(blocked):
    items = create_requests(num_requests=5)
    if blocked:
        items[2].status = RequestStatus.WAITING_FOR_REMOTE_KVS
    else:
        items[2].num_computed_tokens = 1
    queue = FCFSRequestQueue(items)
    admission = LookupAdmission(window=5, margin_s=2, stats_interval_s=0)
    admission.promote(queue, lambda req, _: 4.5 if req == items[3] else None, 4.0)
    assert list(queue) == items


def test_kv_ready_measurement_excludes_load_and_abort():
    req, aborted = create_requests(num_requests=2)
    admission = LookupAdmission(window=0, margin_s=1, stats_interval_s=10)
    admission.observe(req, KV_FETCH_IN_PROGRESS, 2.0)
    admission.observe(req, KV_FETCH_COMPLETED_WAITING, 6.0)
    admission.observe(aborted, KV_FETCH_COMPLETED_WAITING, 6.0)
    aborted.status = RequestStatus.FINISHED_ABORTED
    admission.observe(aborted, None, 7.0)
    req.status = RequestStatus.RUNNING
    admission.observe(req, None, 7.25)
    assert admission.counters["ready_scheduled"] == 1
    assert admission.counters["ready_wait_us_sum"] == 1250000
    assert not admission.ready


@pytest.mark.parametrize(
    "window,margin", [(-1, 1), (257, 1), (4, -1), (4, float("nan"))]
)
def test_invalid_ready_window(window, margin):
    with pytest.raises(ValueError):
        LookupAdmission(window=window, margin_s=margin, stats_interval_s=0)
