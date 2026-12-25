# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real TCP fault tests; the external DMA backend is controlled by the test."""

import time
from contextlib import contextmanager

import msgspec
import pytest
import zmq
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_control import (
    PROTOCOL,
    PushControl,
    PushControlError,
)


class Wire:
    """Real ROUTER/DEALER proxy which can drop or delay control messages."""

    def __init__(self, target, *, drop_register=0, drop_done=0):
        self.context = zmq.Context()
        self.front = self.context.socket(zmq.ROUTER)
        port = self.front.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{port}"
        self.back = self.context.socket(zmq.DEALER)
        self.back.setsockopt(zmq.IDENTITY, b"decode")
        self.back.connect(target)
        self.drop_register = drop_register
        self.drop_done = drop_done
        self.first_registration = None
        self.identity = b"decode"

    def tick(self):
        while self.front.poll(0):
            self.identity, body = self.front.recv_multipart()
            message = msgspec.msgpack.decode(body)
            if message[3] == "REGISTER":
                self.first_registration = body
                if self.drop_register:
                    self.drop_register -= 1
                    continue
            self.back.send(body)
        while self.back.poll(0):
            body = self.back.recv()
            if msgspec.msgpack.decode(body)[2] == "DONE" and self.drop_done:
                self.drop_done -= 1
                continue
            self.front.send_multipart([self.identity, body])

    def replay_registration(self):
        assert self.first_registration is not None
        self.back.send(self.first_registration)

    def close(self):
        self.front.close(linger=0)
        self.back.close(linger=0)
        self.context.term()


def registration(index=0):
    return {
        "request_id": f"decode-{index}",
        "remote_request_id": f"prefill-{index}-abcdef12",
        "decode_engine_id": "decode",
        "remote_engine_id": "prefill",
        "local_block_ids": [[index + 1]],
    }


@contextmanager
def connected(*, drop_register=0, drop_done=0, timeout=5, cancel_timeout=5):
    writes, results = [], []

    def start(reg):
        writes.append(reg["remote_request_id"])
        return True

    producer = PushControl("prefill", "127.0.0.1", start, lambda *_: None)
    consumer = PushControl(
        "decode",
        "127.0.0.1",
        lambda _: False,
        lambda rid, success: results.append((rid, success)),
        retry=0.01,
        timeout=timeout,
        cancel_timeout=cancel_timeout,
    )
    wire = Wire(producer.endpoint, drop_register=drop_register, drop_done=drop_done)
    try:
        yield producer, consumer, wire, writes, results
    finally:
        wire.close()
        consumer.close()
        producer.close()


def drive(producer, consumer, wire, condition, timeout=3):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "Control protocol did not progress"
        consumer.tick()
        wire.tick()
        producer.tick()
        wire.tick()
        # Wait for network readiness, never synchronize with a fixed sleep.
        wire.front.poll(1)


@pytest.mark.parametrize("drop_register,drop_done", [(1, 0), (0, 1), (3, 3)])
def test_lost_registration_and_completion_recover_without_duplicate_write(
    drop_register, drop_done
):
    with connected(drop_register=drop_register, drop_done=drop_done) as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        # Force several registration retries while the real DMA would be active.
        before = producer.counters["duplicate_or_status"]
        drive(
            producer,
            consumer,
            wire,
            lambda: producer.counters["duplicate_or_status"] >= before + 3,
        )
        assert results == []
        assert writes == [reg["remote_request_id"]]
        producer.complete_send(reg["remote_request_id"], True)
        drive(producer, consumer, wire, lambda: not consumer.receives)
        assert results == [(reg["request_id"], True)]
        assert writes == [reg["remote_request_id"]]
        assert producer.peers[b"decode"].sends == {}
        assert producer.peers[b"decode"].floor == 1
        wire.replay_registration()
        drive(producer, consumer, wire, lambda: producer.counters["fenced_replay"] >= 1)
        assert len(writes) == 1


@pytest.mark.parametrize("success", [True, False])
def test_cancel_keeps_destination_pinned_until_all_writes_drain(success):
    with connected() as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        consumer.cancel(reg["request_id"])
        drive(
            producer,
            consumer,
            wire,
            lambda: producer.peers[b"decode"].sends[1].cancelling,
        )
        assert results == [], "D blocks must remain pinned while P can WRITE"
        producer.complete_send(reg["remote_request_id"], success)
        drive(producer, consumer, wire, lambda: not consumer.receives)
        assert results == [(reg["request_id"], False)]
        assert producer.owners == {}


def test_cancel_before_registration_fences_late_registration():
    with connected(drop_register=1) as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: wire.first_registration is not None)
        consumer.cancel(reg["request_id"])
        drive(producer, consumer, wire, lambda: not consumer.receives)
        wire.replay_registration()
        drive(producer, consumer, wire, lambda: producer.counters["fenced_replay"] >= 1)
        assert writes == []
        assert results == [(reg["request_id"], False)]


def test_timeout_cancels_and_reclaims_after_acknowledged_drain():
    with connected(timeout=0.1) as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        drive(
            producer,
            consumer,
            wire,
            lambda: producer.peers[b"decode"].sends[1].cancelling,
        )
        assert results == []
        producer.complete_send(reg["remote_request_id"], True)
        drive(producer, consumer, wire, lambda: not consumer.receives)
        assert results == [(reg["request_id"], False)]
        assert consumer.counters["receive_timeout"] == 1


def test_unreachable_producer_pins_only_its_blocks_until_late_proof():
    with connected(timeout=0.1, cancel_timeout=0.1) as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        drive(
            producer,
            consumer,
            wire,
            lambda: (
                producer.counters["write_started"] == 1
                and consumer.counters["quarantined"] == 1
            ),
        )
        assert results == []
        assert consumer.take_quarantined() == {reg["request_id"]}
        assert not consumer.take_quarantined()
        assert reg["request_id"] in consumer.quarantined
        assert not consumer.receives
        # A new receive for the failed incarnation never advertises blocks.
        rejected = registration(1)
        consumer.add_receive(rejected["request_id"], rejected)
        assert results == [(rejected["request_id"], False)]
        # The original WRITE cannot be reported successful after cancellation.
        producer.complete_send(reg["remote_request_id"], True)
        drive(
            producer,
            consumer,
            wire,
            lambda: not consumer.quarantined and not consumer.receives,
        )
        assert results[-1] == (reg["request_id"], False)
        assert len(results) == 2
        assert len(writes) == 1
        # The peer can be admitted again after proving quiescence.
        fresh = registration(2)
        consumer.add_receive(fresh["request_id"], fresh)
        consumer.connect_receive(fresh["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 2)
        producer.complete_send(fresh["remote_request_id"], True)
        drive(producer, consumer, wire, lambda: not consumer.receives)
        assert results[-1] == (fresh["request_id"], True)


def test_two_decoders_survive_producer_loss_and_complete_on_other_producer():
    """Kill one peer with real TCP registrations pending on two decoders."""
    writes = []
    done = []

    def start(reg):
        writes.append(reg["remote_request_id"])
        return True

    lost = PushControl("prefill", "127.0.0.1", start, lambda *_: None)
    good = PushControl("healthy", "127.0.0.1", start, lambda *_: None)
    consumers = [
        PushControl(
            f"decode-{idx}",
            "127.0.0.1",
            lambda _: False,
            lambda rid, ok: done.append((rid, ok)),
            timeout=1,
            cancel_timeout=0.1,
            retry=0.01,
        )
        for idx in range(2)
    ]

    def pump_until(condition, *servers):
        deadline = time.monotonic() + 4
        while not condition():
            assert time.monotonic() < deadline
            for peer in [*consumers, *servers]:
                peer.tick()
            good.server.poll(1)

    try:
        for idx, d in enumerate(consumers):
            reg = dict(registration(idx), decode_engine_id=d.engine_id)
            d.add_receive(reg["request_id"], reg)
            d.connect_receive(reg["request_id"], lost.endpoint)
        pump_until(lambda: len(writes) == 2, lost)
        lost.close()
        for idx, d in enumerate(consumers):
            d.cancel(registration(idx)["request_id"])
        pump_until(lambda: all(d.counters["quarantined"] == 1 for d in consumers))
        assert done == []
        for idx, d in enumerate(consumers):
            reg = dict(
                registration(idx + 2),
                decode_engine_id=d.engine_id,
                remote_engine_id="healthy",
            )
            d.add_receive(reg["request_id"], reg)
            d.connect_receive(reg["request_id"], good.endpoint)
        pump_until(lambda: len(writes) == 4, good)
        for rid in writes[2:]:
            good.complete_send(rid, True)
        pump_until(lambda: all(not d.receives for d in consumers), good)
        assert sorted(done) == [("decode-2", True), ("decode-3", True)]
        for idx, d in enumerate(consumers):
            assert d.take_quarantined() == {registration(idx)["request_id"]}
            assert len(d.quarantined) == 1
    finally:
        for d in consumers:
            d.close()
        if not lost.server.closed:
            lost.close()
        good.close()


def test_stale_cancel_cannot_supply_proof_from_replacement_producer():
    with connected() as pair:
        producer, consumer, wire, writes, results = pair
        wire.back.send(
            msgspec.msgpack.encode((PROTOCOL, "previous", 1, "CANCEL", None))
        )
        drive(producer, consumer, wire, lambda: producer.counters["stale_target"] == 1)
        assert not producer.peers
        assert not writes and not results


def test_missing_exact_producer_id_is_rejected_before_any_registration():
    with connected() as pair:
        _, consumer, _, writes, _ = pair
        reg = registration()
        del reg["remote_request_id"]
        with pytest.raises(PushControlError, match="exact P request ID"):
            consumer.add_receive(reg["request_id"], reg)
        assert writes == []


def test_terminal_failure_is_reported_once_and_does_not_hold_admission_slots():
    with connected(drop_done=2) as pair:
        producer, consumer, wire, writes, results = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        producer.complete_send(reg["remote_request_id"], False)
        drive(producer, consumer, wire, lambda: not consumer.receives)
        assert results == [(reg["request_id"], False)]


def test_released_sequence_watermark_bounds_long_running_server_state():
    with connected() as pair:
        producer, consumer, wire, writes, results = pair
        for index in range(256):
            reg = registration(index)
            consumer.add_receive(reg["request_id"], reg)
            consumer.connect_receive(reg["request_id"], wire.endpoint)
            drive(producer, consumer, wire, lambda i=index: len(writes) == i + 1)
            producer.complete_send(reg["remote_request_id"], True)
            drive(producer, consumer, wire, lambda: not consumer.receives)
        peer = producer.peers[b"decode"]
        assert len(results) == 256
        assert peer.floor == 256
        assert peer.released == set()
        assert peer.sends == {}


def test_same_attempt_cannot_change_destination_blocks():
    with connected() as pair:
        producer, consumer, wire, writes, _ = pair
        reg = registration()
        consumer.add_receive(reg["request_id"], reg)
        consumer.connect_receive(reg["request_id"], wire.endpoint)
        drive(producer, consumer, wire, lambda: len(writes) == 1)
        changed = dict(reg, local_block_ids=[[999]])
        wire.back.send(
            msgspec.msgpack.encode((PROTOCOL, "prefill", 1, "REGISTER", changed))
        )
        with pytest.raises(PushControlError, match="different KV blocks"):
            drive(producer, consumer, wire, lambda: False)
        assert len(writes) == 1
