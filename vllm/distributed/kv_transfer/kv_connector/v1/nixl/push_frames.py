# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded framing for NIXL PUSH_REG messages above the UCX eager limit."""

import hashlib
import struct
import time
from collections import OrderedDict

# 0xc1 is never a valid msgpack leading byte. Short registrations stay unchanged.
MARKER = b"\xc1"
_HEADER = struct.Struct("!16sHH")
_CHUNK = 3968
_MAX_PARTS = 1024
_MAX_PENDING = 64
_TTL = 10.0


def frames(payload: bytes) -> tuple[bytes, ...]:
    if len(payload) <= _CHUNK:
        return (payload,)
    count = (len(payload) + _CHUNK - 1) // _CHUNK
    if count > _MAX_PARTS:
        raise ValueError("PUSH_REG payload exceeds framing limit")
    key = hashlib.blake2s(payload, digest_size=16).digest()
    return tuple(
        MARKER + _HEADER.pack(key, i, count) + payload[i * _CHUNK : (i + 1) * _CHUNK]
        for i in range(count)
    )


class Registrations:
    """Owned by one writer. Incomplete messages never reach the RDMA writer."""

    def __init__(self):
        self.pending: OrderedDict[bytes, tuple[float, int, dict[int, bytes]]] = (
            OrderedDict()
        )

    def feed(self, frame: bytes) -> bytes | None:
        if not frame.startswith(MARKER):
            return frame
        if len(frame) <= 1 + _HEADER.size:
            raise ValueError("empty PUSH_REG fragment")
        key, index, count = _HEADER.unpack_from(frame, 1)
        data = frame[1 + _HEADER.size :]
        if not (2 <= count <= _MAX_PARTS and index < count and len(data) <= _CHUNK):
            raise ValueError("invalid PUSH_REG fragment")
        now = time.monotonic()
        while self.pending and next(iter(self.pending.values()))[0] <= now:
            self.pending.popitem(last=False)
        if key not in self.pending:
            if len(self.pending) >= _MAX_PENDING:
                self.pending.popitem(last=False)
            self.pending[key] = (now + _TTL, count, {})
        _, expected, parts = self.pending[key]
        if count != expected or parts.setdefault(index, data) != data:
            del self.pending[key]
            raise ValueError("conflicting PUSH_REG fragments")
        if len(parts) != count:
            return None
        del self.pending[key]
        payload = b"".join(parts[i] for i in range(count))
        if hashlib.blake2s(payload, digest_size=16).digest() != key:
            raise ValueError("corrupt PUSH_REG payload")
        return payload
