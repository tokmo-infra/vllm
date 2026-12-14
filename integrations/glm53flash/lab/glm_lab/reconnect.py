# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the real rank-specific boot handshake on a new local connection."""

import zmq
from zmq.utils.monitor import recv_monitor_message


class Reconnect:
    def __init__(self, stack, poller, dealer, payload):
        self.inner = poller
        self.dealer = dealer
        self.payload = payload
        self.disconnected = False
        self.monitor = stack.enter_context(
            dealer.get_monitor_socket(
                events=zmq.EVENT_DISCONNECTED | zmq.EVENT_HANDSHAKE_SUCCEEDED
            )
        )
        self.register(self.monitor, zmq.POLLIN)

    def register(self, *args):
        self.inner.register(*args)

    def poll(self):
        events = self.inner.poll()
        if len(events) == 1 and events[0][0] is not self.monitor:
            return events
        data = []
        for sock, mask in events:
            if sock is not self.monitor:
                data.append((sock, mask))
                continue
            event = recv_monitor_message(sock)["event"]
            if event == zmq.EVENT_DISCONNECTED:
                self.disconnected = True
            elif event == zmq.EVENT_HANDSHAKE_SUCCEEDED and self.disconnected:
                self.dealer.send(self.payload)
                self.disconnected = False
        return data
