# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acknowledged control for NIXL WRITE; all methods run on the writer thread.

TCP carries registration/status only. NIXL still carries every KV byte.
An attempt is (D worker incarnation, per-P sequence). Released sequences are
fenced by a watermark, so delayed messages cannot start a second WRITE.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from typing import Any

import msgspec
import zmq

PROTOCOL = 1
TERMINAL = frozenset({"DONE", "FAILED", "CANCELLED"})


class PushControlError(RuntimeError):
    """Safety cannot be established; retain blocks and fail the worker closed."""


@dataclass
class Receive:
    registration: dict[str, Any]
    deadline: float
    endpoint: str = ""
    sequence: int = 0
    next_send: float = 0
    cancelling: bool = False
    cancel_deadline: float = 0
    releasing: bool = False


@dataclass
class Send:
    registration: dict[str, Any]
    state: str = "ACTIVE"
    cancelling: bool = False


@dataclass
class SenderPeer:
    floor: int = 0
    released: set[int] = field(default_factory=set)
    sends: dict[int, Send] = field(default_factory=dict)

    def is_released(self, sequence: int) -> bool:
        return sequence <= self.floor or sequence in self.released

    def release(self, sequence: int) -> None:
        self.sends.pop(sequence, None)
        self.released.add(sequence)
        while self.floor + 1 in self.released:
            self.floor += 1
            self.released.remove(self.floor)


class PushControl:
    """Nonblocking control pump with idempotent admission and safe cancellation.

    Args:
        engine_id: Unique worker incarnation, shared with the NIXL handshake.
        host: Address reachable by the peer (an ephemeral TCP port is bound).
        start_write: Return True only after reserving the exact P request and
            submitting its WRITE. False means retry later, with no WRITE made.
        receive_done: Called once, only after P proves every WRITE quiescent.
        timeout: Seconds before asking P to cancel an incomplete receive.
        cancel_timeout: Seconds to wait for proof before isolating these blocks.
        retry: Status retry interval; terminal results are also sent immediately.
        max_records: Backpressure bound, including out-of-order tombstones.

    """

    def __init__(
        self,
        engine_id: str,
        host: str,
        start_write: Callable[[dict[str, Any]], bool],
        receive_done: Callable[[str, bool], None],
        *,
        timeout: float = 120,
        cancel_timeout: float = 30,
        retry: float = 0.25,
        max_records: int = 65536,
        clock: Callable[[], float] = time.monotonic,
    ):
        if min(timeout, cancel_timeout, retry) <= 0 or max_records < 1:
            raise ValueError("Push control limits must be positive")
        self.engine_id = engine_id
        self.start_write = start_write
        self.receive_done = receive_done
        self.timeout = timeout
        self.cancel_timeout = cancel_timeout
        self.retry = retry
        self.max_records = max_records
        self.clock = clock
        self.counters: Counter[str] = Counter()
        self.receives: dict[str, Receive] = {}
        # A lost producer can leave DMA outstanding. Never manufacture a
        # completion. The scheduler fails the request but retains its blocks.
        self.quarantined: dict[str, Receive] = {}
        self._blocked: Counter[str] = Counter()
        self._quarantine_events: SimpleQueue[str] = SimpleQueue()
        self._next_probe = 0.0
        self.peers: dict[bytes, SenderPeer] = {}
        self.owners: dict[str, tuple[bytes, int]] = {}
        self.clients: dict[str, zmq.Socket] = {}
        self.sequences: Counter[str] = Counter()
        self.by_sequence: dict[tuple[str, int], str] = {}
        self.context = zmq.Context()
        self.server = self.context.socket(zmq.ROUTER)
        self.server.setsockopt(zmq.LINGER, 0)
        self.server.setsockopt(zmq.ROUTER_MANDATORY, 1)
        self.server.setsockopt(zmq.ROUTER_HANDOVER, 1)
        port = self.server.bind_to_random_port(f"tcp://{host}")
        self.endpoint = f"tcp://{host}:{port}"

    def close(self) -> None:
        for client in self.clients.values():
            client.close(linger=0)
        self.server.close(linger=0)
        self.context.term()

    def add_receive(self, request_id: str, registration: dict[str, Any]) -> None:
        if request_id in self.receives or request_id in self.quarantined:
            raise PushControlError("Duplicate local receive")
        if not registration.get("remote_request_id"):
            raise PushControlError("Reliable push requires the exact P request ID")
        # No block addresses have been sent for a new admission yet.
        if (
            self._blocked[registration["remote_engine_id"]]
            or len(self.receives) + len(self.quarantined) >= self.max_records
        ):
            self.counters["rejected_before_registration"] += 1
            self.receive_done(request_id, False)
            return
        self.receives[request_id] = Receive(
            registration=registration, deadline=self.clock() + self.timeout
        )

    def connect_receive(self, request_id: str, endpoint: str) -> None:
        receive = self.receives.get(request_id)
        if receive is None or receive.endpoint:
            return
        if endpoint not in self.clients:
            client = self.context.socket(zmq.DEALER)
            client.setsockopt(zmq.LINGER, 0)
            client.setsockopt(zmq.IDENTITY, self.engine_id.encode())
            client.setsockopt(zmq.IMMEDIATE, 1)
            client.connect(endpoint)
            self.clients[endpoint] = client
        self.sequences[endpoint] += 1
        receive.endpoint = endpoint
        receive.sequence = self.sequences[endpoint]
        self.by_sequence[endpoint, receive.sequence] = request_id

    def cancel(self, request_id: str) -> None:
        receive = self.receives.get(request_id)
        if receive is None or receive.releasing or receive.cancelling:
            return
        if not receive.endpoint:
            # No registration has ever left this worker.
            self.receive_done(request_id, False)
            del self.receives[request_id]
            self.counters["cancel_before_registration"] += 1
            return
        receive.cancelling = True
        receive.cancel_deadline = self.clock() + self.cancel_timeout
        receive.next_send = 0
        self.counters["cancel_requested"] += 1

    def complete_send(self, producer_request_id: str, success: bool) -> None:
        """Called only after all NIXL handles have terminated and been released."""
        key = self.owners.pop(producer_request_id, None)
        if key is None:
            return
        identity, sequence = key
        send = self.peers[identity].sends[sequence]
        send.state = (
            "CANCELLED" if send.cancelling else ("DONE" if success else "FAILED")
        )
        self.counters["write_" + send.state.lower()] += 1
        self._reply(identity, sequence, send.state)

    def _reply(self, identity: bytes, sequence: int, state: str) -> None:
        try:
            self.server.send_multipart(
                [identity, msgspec.msgpack.encode((PROTOCOL, sequence, state))],
                flags=zmq.NOBLOCK,
            )
        except zmq.ZMQError as error:
            if error.errno not in (zmq.EAGAIN, zmq.EHOSTUNREACH):
                raise
            self.counters["reply_retry"] += 1

    def _request(self, identity: bytes, body: bytes) -> None:
        version, target, sequence, operation, registration = msgspec.msgpack.decode(
            body
        )
        if version != PROTOCOL or sequence < 1:
            raise PushControlError("Incompatible control message")
        if target != self.engine_id:
            # An ephemeral endpoint can be reused after P restarts. A new
            # incarnation cannot acknowledge a WRITE issued by the old one.
            self.counters["stale_target"] += 1
            return
        peer = self.peers.setdefault(identity, SenderPeer())
        if peer.is_released(sequence):
            state = "CANCELLED" if operation == "CANCEL" else "RELEASED"
            self._reply(identity, sequence, state)
            self.counters["fenced_replay"] += 1
            return
        send = peer.sends.get(sequence)
        if operation == "RELEASE":
            if send is None or send.state not in TERMINAL:
                raise PushControlError("Release before WRITE quiescence")
            peer.release(sequence)
            self._reply(identity, sequence, "RELEASED")
            return
        if send is not None:
            if (
                operation == "REGISTER"
                and send.registration
                and registration != send.registration
            ):
                raise PushControlError("Attempt reused with different KV blocks")
            if operation == "CANCEL" and send.state not in TERMINAL:
                send.cancelling = True
            self._reply(identity, sequence, send.state)
            self.counters["duplicate_or_status"] += 1
            return
        if operation == "CANCEL":
            # Serialized with registration/WRITE submission on this thread.
            peer.sends[sequence] = Send({}, state="CANCELLED")
            self._reply(identity, sequence, "CANCELLED")
            return
        if operation != "REGISTER":
            raise PushControlError("Unknown control operation")
        if (
            registration["decode_engine_id"].encode() != identity
            or registration["remote_engine_id"] != self.engine_id
        ):
            raise PushControlError("Registration worker incarnation mismatch")
        producer_id = registration["remote_request_id"]
        if producer_id in self.owners:
            # A different attempt must never WRITE the same source concurrently.
            self._reply(identity, sequence, "WAIT")
            return
        if len(peer.sends) + len(peer.released) >= self.max_records:
            self._reply(identity, sequence, "WAIT")
            return
        if not self.start_write(registration):
            self._reply(identity, sequence, "WAIT")
            return
        peer.sends[sequence] = Send(registration)
        self.owners[producer_id] = (identity, sequence)
        self.counters["write_started"] += 1
        self._reply(identity, sequence, "ACTIVE")

    def _response(self, endpoint: str, body: bytes) -> None:
        version, sequence, state = msgspec.msgpack.decode(body)
        if version != PROTOCOL:
            raise PushControlError("Incompatible push control response")
        request_id = self.by_sequence.get((endpoint, sequence))
        if request_id is None:
            return
        receive = self.receives.get(request_id)
        if receive is None:
            # A late terminal reply from the original P is the only proof
            # permitting normal failure completion and block reclamation.
            if state not in TERMINAL:
                return
            receive = self.quarantined.pop(request_id)
            self.receives[request_id] = receive
            peer = receive.registration["remote_engine_id"]
            self._blocked[peer] -= 1
            if not self._blocked[peer]:
                del self._blocked[peer]
            self.counters["quarantine_drained"] += 1
        if receive.releasing:
            if state == "RELEASED":
                del self.by_sequence[endpoint, sequence]
                del self.receives[request_id]
            return
        if state in TERMINAL:
            self.receive_done(request_id, state == "DONE" and not receive.cancelling)
            receive.releasing = True
            receive.next_send = 0
            self.counters["receive_" + state.lower()] += 1
        elif state not in ("WAIT", "ACTIVE"):
            raise PushControlError("Unproven receive completion")

    def take_quarantined(self) -> set[str] | None:
        """Report uncertain receives to the engine without claiming DMA stopped."""
        if self._quarantine_events.empty():
            return None
        result: set[str] = set()
        try:
            while True:
                result.add(self._quarantine_events.get_nowait())
        except Empty:
            return result

    def _probe_quarantined(self, now: float) -> None:
        # Keep old state off the normal per-step retry path. Retry CANCEL
        # only. No registration can be replayed after quarantine.
        if not self.quarantined or now < self._next_probe:
            return
        self._next_probe = now + max(5.0, self.retry)
        for receive in self.quarantined.values():
            self._send_status(receive, now)

    def tick(self) -> None:
        """Drain available messages and retry without blocking the model thread."""
        for _ in range(256):
            try:
                identity, body = self.server.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            self._request(identity, body)
        for endpoint, client in self.clients.items():
            for _ in range(256):
                try:
                    body = client.recv(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                self._response(endpoint, body)
        now = self.clock()
        self._probe_quarantined(now)
        for request_id, receive in list(self.receives.items()):
            if not receive.releasing:
                if now >= receive.deadline and not receive.cancelling:
                    self.counters["receive_timeout"] += 1
                    self.cancel(request_id)
                    if request_id not in self.receives:
                        continue
                if receive.cancelling and now >= receive.cancel_deadline:
                    self.quarantined[request_id] = self.receives.pop(request_id)
                    self._blocked[receive.registration["remote_engine_id"]] += 1
                    self._quarantine_events.put(request_id)
                    self.counters["quarantined"] += 1
                    continue
            if not receive.endpoint or now < receive.next_send:
                continue
            self._send_status(receive, now)

    def _send_status(self, receive: Receive, now: float) -> None:
        operation = (
            "RELEASE"
            if receive.releasing
            else ("CANCEL" if receive.cancelling else "REGISTER")
        )
        message = (
            PROTOCOL,
            receive.registration["remote_engine_id"],
            receive.sequence,
            operation,
            receive.registration if operation == "REGISTER" else None,
        )
        try:
            self.clients[receive.endpoint].send(
                msgspec.msgpack.encode(message), flags=zmq.NOBLOCK
            )
        except zmq.Again:
            self.counters["connection_retry"] += 1
        self.counters["sent_" + operation.lower()] += 1
        receive.next_send = now + self.retry
