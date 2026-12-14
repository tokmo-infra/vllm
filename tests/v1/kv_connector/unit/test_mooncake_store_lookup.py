# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
import zmq

from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import CircuitBreaker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    MooncakeLookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    encode_lookup_response,
)

pytestmark = pytest.mark.cpu_test

LOOKUP_TIMEOUT_S = 0.5


@pytest.fixture
def lookup_peer_type() -> int:
    return zmq.REP


@pytest.fixture
def lookup_options(request: pytest.FixtureRequest) -> dict[str, float]:
    return getattr(request, "param", {})


@pytest.fixture
def lookup_service(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    lookup_peer_type: int,
    lookup_options: dict[str, float],
) -> Iterator[tuple[worker.LookupKeyClient, zmq.Socket]]:
    monkeypatch.setattr(worker, "LOOKUP_BREAKER_COOLDOWN_S", 0.5)
    monkeypatch.setattr(
        worker, "LOOKUP_BREAKER_FAILURE_THRESHOLD", getattr(request, "param", 1)
    )
    # Keep Unix socket paths below the platform limit.
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        config = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "lookup_prefetch_limit": 1,
                    "lookup_timeout_s": LOOKUP_TIMEOUT_S,
                    **lookup_options,
                },
            ),
        )
        context = zmq.Context()
        peer = context.socket(lookup_peer_type)
        peer.setsockopt(zmq.RCVTIMEO, 2000)
        peer.bind(worker.get_zmq_rpc_path_lookup(config))
        client = worker.LookupKeyClient(config)
        try:
            yield client, peer
        finally:
            client.executor.shutdown(wait=True, cancel_futures=True)
            client.close()
            client.ctx.term()
            peer.close(linger=0)
            context.term()


def _resolve_lookup(
    client: worker.LookupKeyClient, req_id: str, mode: str
) -> MooncakeLookupResult:
    if mode == "prefetch":
        assert client.prefetch(req_id, 128, [])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.lookup(req_id, 128, [], non_block=mode != "blocking")
        if result is not None:
            return result
        threading.Event().wait(0.001)
    raise AssertionError("lookup remained pending")


@pytest.mark.parametrize("mode", ["blocking", "async", "prefetch"])
def test_slow_lookup_returns_miss_and_recovers_without_stale_reply(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket], mode: str
) -> None:
    client, peer = lookup_service
    release_reply = threading.Event()
    errors: list[Exception] = []

    def serve() -> None:
        try:
            peer.recv_multipart()
            assert release_reply.wait(10)
            peer.send(encode_lookup_response(MooncakeLookupResult(32)))
            peer.recv_multipart()
            peer.send(encode_lookup_response(MooncakeLookupResult(16)))
        except Exception as exc:
            errors.append(exc)

    server = threading.Thread(target=serve)
    server.start()
    with ThreadPoolExecutor(max_workers=1) as requests:
        try:
            # The outer timeout also makes this test fail promptly on the base.
            result = requests.submit(_resolve_lookup, client, "slow", mode).result(5)
            assert result.hit_length == 0
            assert client.circuit_breaker.is_open
            assert client.lookup("skip", 128, []).hit_length == 0

            # Recovery must ignore the abandoned request's 32-token reply.
            release_reply.set()
            deadline = time.monotonic() + 5
            while client.circuit_breaker.is_open:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
            assert client.lookup("recovered", 128, []).hit_length == 16
            assert not client.circuit_breaker.is_open
        finally:
            release_reply.set()
            server.join(10)
    assert not server.is_alive()
    assert not errors


def test_blocking_lookup_expiring_in_queue_returns_miss_without_failure(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    release_executor = threading.Event()
    client.executor.submit(release_executor.wait)
    try:
        assert client.lookup("queued", 128, []).hit_length == 0
        assert not client.circuit_breaker.is_open
    finally:
        release_executor.set()


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
@pytest.mark.parametrize("lookup_peer_type", [zmq.ROUTER])
@pytest.mark.parametrize("mode", ["blocking", "async", "prefetch"])
@pytest.mark.parametrize("reply_to_current", [True, False])
def test_late_reply_during_next_lookup_keeps_waiting_within_deadline(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
    reply_to_current: bool,
) -> None:
    client, peer = lookup_service
    stale_reply_discarded = threading.Event()
    errors: list[Exception] = []
    recv = zmq.Socket.recv

    def observe_recv(socket, *args, **kwargs):
        try:
            return recv(socket, *args, **kwargs)
        except zmq.Again:
            # Observe the real transport discarding the obsolete correlation
            # ID. Only then may the external peer deliver the current reply.
            stale_reply_discarded.set()
            raise

    monkeypatch.setattr(zmq.Socket, "recv", observe_recv)

    def serve() -> None:
        try:
            abandoned = peer.recv_multipart()
            current = peer.recv_multipart()
            peer.send_multipart(
                abandoned[:3] + [encode_lookup_response(MooncakeLookupResult(32))]
            )
            assert stale_reply_discarded.wait(5)
            if reply_to_current:
                peer.send_multipart(
                    current[:3] + [encode_lookup_response(MooncakeLookupResult(16))]
                )
        except Exception as exc:
            errors.append(exc)

    server = threading.Thread(target=serve)
    server.start()
    try:
        assert _resolve_lookup(client, "abandoned", mode).hit_length == 0
        client.executor.submit(lambda: None).result(timeout=5)
        caplog.clear()
        with ThreadPoolExecutor(max_workers=1) as requests:
            result = requests.submit(_resolve_lookup, client, "current", mode).result(5)
        assert stale_reply_discarded.is_set()
        assert result.hit_length == (16 if reply_to_current else 0)
        assert "Resource temporarily unavailable" not in caplog.text
        assert not client.circuit_breaker.is_open
        if not reply_to_current:
            assert "Mooncake lookup failed for current" in caplog.text
    finally:
        server.join(10)
    assert not server.is_alive()
    assert not errors


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
@pytest.mark.parametrize("burst_size", [64, 512])
def test_async_burst_queues_multiple_lookups_and_starts_each_rpc_budget_on_dispatch(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket], burst_size: int
) -> None:
    client, peer = lookup_service
    first_received = threading.Event()
    release_first = threading.Event()
    stop = threading.Event()
    errors: list[Exception] = []

    def serve() -> None:
        try:
            peer.recv_multipart()
            first_received.set()
            assert release_first.wait(5)
            peer.send(encode_lookup_response(MooncakeLookupResult(32)))
            while not stop.is_set():
                if peer.poll(100):
                    peer.recv_multipart()
                    peer.send(encode_lookup_response(MooncakeLookupResult(16)))
        except Exception as exc:
            errors.append(exc)

    server = threading.Thread(target=serve)
    server.start()
    try:
        assert client.lookup("slow", 128, [], non_block=True) is None
        assert first_received.wait(5)
        pending = [f"burst-{index}" for index in range(burst_size)]
        assert client.prefetch(pending[0], 128, [])
        for req_id in pending:
            assert client.lookup(req_id, 128, [], non_block=True) is None
        assert len(client._lookups) == worker.LOOKUP_MAX_OUTSTANDING
        queued = client._lookups[pending[0]].future
        assert not queued.running()
        assert client._lookups["slow"].future.result(timeout=3).hit_length == 0
        release_first.set()
        assert queued.result(timeout=5).hit_length == 16
        deadline = time.monotonic() + 15
        while pending:
            assert time.monotonic() < deadline, f"{len(pending)} lookups still waiting"
            for req_id in pending[:]:
                result = client.lookup(req_id, 128, [], non_block=True)
                if result is not None:
                    assert result.hit_length == 16
                    pending.remove(req_id)
                    client.discard(req_id)
            assert not client.circuit_breaker.is_open
            stop.wait(0.001)
    finally:
        release_first.set()
        stop.set()
        server.join(5)
    assert not server.is_alive()
    assert not errors


def test_circuit_breaker_reopens_after_failed_retry(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    breaker = CircuitBreaker("Test", 30, failure_threshold=3, probe_window_s=5)
    assert not breaker.is_open
    for _ in range(2):
        breaker.record_failure()
        assert not breaker.is_open
    breaker.record_success()
    for _ in range(2):
        breaker.record_failure()
        assert not breaker.is_open
    breaker.record_failure()
    assert breaker.is_open
    assert "3 consecutive failures; skipping requests for 30 seconds" in caplog.text
    clock[0] = 130
    assert not breaker.is_open
    # After the cooldown a single probe is admitted; others keep skipping.
    assert breaker.allow()
    assert breaker.is_open
    assert not breaker.allow()
    breaker.record_failure()
    clock[0] = 159
    assert breaker.is_open
    clock[0] = 160
    assert breaker.allow()
    # A probe that never reports back frees the slot after the probe window.
    clock[0] = 164
    assert not breaker.allow()
    clock[0] = 165
    assert breaker.allow()
    breaker.record_success()
    assert not breaker.is_open
    assert breaker.allow()
    assert breaker.allow()


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
def test_failed_lookup_counts_once_toward_threshold(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    # The bound peer sends no replies; each request times out once.
    for index in range(3):
        assert client.lookup(f"failed-{index}", 128, []).hit_length == 0
        assert client.circuit_breaker.is_open == (index == 2)


@pytest.mark.parametrize("lookup_service", [2], indirect=True)
def test_discard_queued_lookup_releases_slot_without_updating_breaker(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    client.circuit_breaker.record_failure()
    release_executor = threading.Event()
    client.executor.submit(release_executor.wait)
    queued = [f"queued-{index}" for index in range(worker.LOOKUP_MAX_OUTSTANDING)]
    try:
        for req_id in queued:
            assert client.lookup(req_id, 128, [], non_block=True) is None
        assert client.lookup("replacement", 128, [], non_block=True) is None
        assert "replacement" not in client._lookups
        cancelled = client._lookups[queued[0]].future
        client.discard(queued.pop(0))
        assert cancelled.cancelled()
        assert client.lookup("replacement", 128, [], non_block=True) is None
        assert "replacement" in client._lookups
    finally:
        for req_id in queued + ["replacement"]:
            client.discard(req_id)
        release_executor.set()
    assert not client.circuit_breaker.is_open
    assert client.lookup("failed", 128, []).hit_length == 0
    assert client.circuit_breaker.is_open


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
def test_cached_hit_does_not_reset_newer_failures(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service

    def serve() -> None:
        peer.recv_multipart()
        peer.send(encode_lookup_response(MooncakeLookupResult(16)))

    server = threading.Thread(target=serve)
    server.start()
    try:
        assert _resolve_lookup(client, "cached", "async").hit_length == 16
        for index in range(3):
            assert client.lookup(f"failed-{index}", 128, []).hit_length == 0
            assert client.circuit_breaker.is_open == (index == 2)
            if index < 2:
                assert client.lookup("cached", 128, [], non_block=True).hit_length == 16
    finally:
        server.join(10)
    assert not server.is_alive()


@pytest.mark.parametrize(
    "lookup_options",
    [{"lookup_stats_interval_s": 30.0, "lookup_prefetch_ttl_s": 5.0}],
    indirect=True,
)
def test_ready_lookup_deadline_does_not_consume_or_refresh(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service
    assert client.lookup("a", 128, [], non_block=True) is None
    peer.recv_multipart()
    assert client.lookup_hit_deadline("a", 128, [], time.monotonic()) is None
    peer.send(encode_lookup_response(MooncakeLookupResult(64)))
    # Wait for the completion callback on the real serial executor.
    client.executor.submit(time.monotonic).result(timeout=3)
    now = time.monotonic()
    deadline = client.lookup_hit_deadline("a", 128, [], now)
    assert deadline is not None and now < deadline <= now + 5.0
    assert client.lookup_hit_deadline("a", 256, [], now) is None
    assert client.lookup_hit_deadline("a", 128, [], deadline + 0.01) is None
    assert client.lookup_hit_deadline("a", 128, [], now) == deadline
    assert _resolve_lookup(client, "a", "async").hit_length == 64
    assert _resolve_lookup(client, "a", "async").hit_length == 64
    client.consume("a")
    assert client.lookup_hit_deadline("a", 128, [], now) is None
    assert client.lookup_counters["submitted"] == 1
    assert client.lookup_counters["reused"] == 1
    assert client.lookup_counters["consumed"] == 1
    assert not peer.poll(0)


@pytest.mark.parametrize(
    "lookup_options",
    [{"lookup_stats_interval_s": 30.0, "lookup_prefetch_ttl_s": 0.0}],
    indirect=True,
)
def test_expired_lookup_is_counted_separately_from_pending_and_changed(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service
    assert client.lookup("a", 128, [], non_block=True) is None
    peer.recv_multipart()
    assert client.lookup("a", 128, [], non_block=True) is None
    assert client.lookup_counters["submitted"] == 1
    peer.send(encode_lookup_response(MooncakeLookupResult(64)))
    client.executor.submit(time.monotonic).result(timeout=3)
    assert client.lookup("a", 128, [], non_block=True) is None
    peer.recv_multipart()
    assert client.lookup_counters["expired_unread"] == 1
    peer.send(encode_lookup_response(MooncakeLookupResult(64)))
    client.executor.submit(time.monotonic).result(timeout=3)
    assert client.lookup("a", 256, [], non_block=True) is None
    peer.recv_multipart()
    peer.send(encode_lookup_response(MooncakeLookupResult(0)))
    client.executor.submit(time.monotonic).result(timeout=3)
    assert client.lookup_counters["signature_changed"] == 1
    assert client.lookup_counters["expired_unread"] == 1
    assert client.lookup_counters["submitted"] == 3
    assert client.lookup_hit_deadline("a", 256, [], time.monotonic()) is None
    client.discard("a")


@pytest.mark.parametrize(
    "lookup_options",
    [{"lookup_max_outstanding": 0, "lookup_stats_interval_s": 30.0}],
    indirect=True,
)
def test_uncapped_queued_lookup_keeps_rpc_budget_and_cached_result(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service
    # Occupy the serial executor without making a slow RPC or tripping the breaker.
    release = threading.Event()
    blocker = client.executor.submit(release.wait, 5)
    try:
        for i in range(512):
            assert client.lookup(str(i), 128, [], non_block=True) is None
        assert client.lookup_counters["submitted"] == 512
        assert client.lookup_counters["slot_full"] == 0
        for i in range(511):
            client.discard(str(i))
        # Even after a full RPC timeout the last job is still queued and unique.
        assert not release.wait(LOOKUP_TIMEOUT_S + 0.05)
        assert client.lookup("511", 128, [], non_block=True) is None
        assert client.lookup_counters["submitted"] == 512
        assert not peer.poll(0)
    finally:
        release.set()
    assert blocker.result(timeout=2)
    peer.recv_multipart()
    peer.send(encode_lookup_response(MooncakeLookupResult(96)))
    assert _resolve_lookup(client, "511", "async").hit_length == 96
    assert _resolve_lookup(client, "511", "async").hit_length == 96
    assert not client.circuit_breaker.is_open
    stats = client.lookup_stats()
    assert stats["dispatched"] == stats["rpc_completed"] == 1
    assert stats["queue_wait_us_sum"] >= LOOKUP_TIMEOUT_S * 1e6
    assert stats["queued_beyond_rpc_budget"] == 1
    assert stats["rpc_errors"] == 0
    assert not peer.poll(0)


@pytest.mark.parametrize(
    "lookup_options",
    [{"lookup_max_outstanding": 1, "lookup_stats_interval_s": 30.0}],
    indirect=True,
)
def test_custom_limit_defers_instead_of_returning_a_miss(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service
    assert client.lookup("running", 128, [], non_block=True) is None
    peer.recv_multipart()
    assert client.lookup("next", 128, [], non_block=True) is None
    assert client.lookup_counters["slot_full"] == 1
    peer.send(encode_lookup_response(MooncakeLookupResult(64)))
    assert _resolve_lookup(client, "running", "async").hit_length == 64
    client.executor.submit(time.monotonic).result(timeout=2)
    assert client.lookup("next", 128, [], non_block=True) is None
    peer.recv_multipart()
    peer.send(encode_lookup_response(MooncakeLookupResult(32)))
    assert _resolve_lookup(client, "next", "async").hit_length == 32
    assert client.lookup_counters["submitted"] == 2


@pytest.mark.parametrize("value", [True, -1, 0.5, "0"])
def test_invalid_outstanding_limit(value: object) -> None:
    config = VllmConfig(
        device_config=DeviceConfig("cpu"),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MooncakeStoreConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lookup_max_outstanding": value},
        ),
    )
    with pytest.raises(ValueError, match="lookup_max_outstanding"):
        worker.LookupKeyClient(config)


@pytest.mark.parametrize(
    "lookup_options",
    [
        {
            "lookup_max_outstanding": 0,
            "lookup_stats_interval_s": 30.0,
            "lookup_prefetch_ttl_s": 5.0,
            "lookup_timeout_s": 5.0,
        }
    ],
    indirect=True,
)
def test_uncapped_burst_reuses_each_of_512_serial_replies(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service
    for i in range(512):
        assert client.lookup(str(i), 128, [], non_block=True) is None
    assert client.lookup_stats()["submitted"] == 512
    for i in range(512):
        peer.recv_multipart()
        peer.send(encode_lookup_response(MooncakeLookupResult(i % 128 + 1)))
    client.executor.submit(time.monotonic).result(timeout=3)
    for i in range(512):
        result = client.lookup(str(i), 128, [], non_block=True)
        assert result is not None and result.hit_length == i % 128 + 1
        client.consume(str(i))
    stats = client.lookup_stats()
    assert stats["rpc_completed"] == stats["submitted"] == stats["consumed"] == 512
    assert stats["rpc_timeouts"] == stats["slot_full"] == stats["rpc_errors"] == 0
    assert not peer.poll(0)
