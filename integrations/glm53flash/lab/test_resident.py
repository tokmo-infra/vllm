# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import multiprocessing
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import zmq
from glm_lab.reconnect import Reconnect
from glm_lab.resident import Admission, Supervisor


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream(self):
        started, done = asyncio.Event(), asyncio.Event()

        async def serve(*_):
            started.set()
            await done.wait()

        controller, pipe = multiprocessing.Pipe()
        self.addCleanup(controller.close)
        self.addCleanup(pipe.close)
        gate = Admission(serve, pipe)
        scope = {"type": "http"}
        stream = asyncio.create_task(gate(scope, None, None))
        await started.wait()
        controller.send("pause")
        gate.command()
        self.assertEqual(controller.recv(), (False, 1))
        done.set()
        await stream
        controller.send("pause")
        gate.command()
        self.assertEqual(controller.recv(), (True, 0))
        events = []

        async def send(event):
            events.append(event)

        await gate(scope, None, send)
        self.assertEqual(events[0]["status"], 503)
        controller.send("resume")
        gate.command()
        self.assertEqual(controller.recv(), (False, 0))

    async def test_cancel(self):
        async def serve(*_):
            raise asyncio.CancelledError

        gate = Admission(serve, None)
        with self.assertRaises(asyncio.CancelledError):
            await gate({"type": "http"}, None, None)
        self.assertEqual(gate.active, 0)


class ResidentTests(unittest.TestCase):
    def test_no_spare(self):
        s = Supervisor(None, 1, (), "")
        s.current = Mock()
        with self.assertRaises(ValueError):
            s.replace()
        s.current.proc.terminate.assert_not_called()

    def test_rank_busy(self):
        s = Supervisor(None, 1, (), "")
        s.current, s.spare = Mock(), Mock()
        s.current.read.side_effect = [(True, 0), (False, 0)]
        s.idle = Mock(side_effect=ValueError("rank busy"))
        with self.assertRaisesRegex(ValueError, "rank busy"):
            s.replace()
        s.current.proc.terminate.assert_not_called()
        s.current.pipe.send.assert_called_with("resume")
        s.spare.pipe.send.assert_not_called()

    def test_real_dealer(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            zmq.Context() as ctx,
            ExitStack() as stack,
        ):
            address = "ipc://" + str(Path(tmp) / "api")
            dealer = stack.enter_context(ctx.socket(zmq.DEALER))
            dealer.linger = 0
            dealer.identity = b"rank"
            poller = zmq.Poller()
            poller.register(dealer, zmq.POLLIN)
            reconnect = Reconnect(stack, poller, dealer, b"real ready")
            # Bound the negative case, too: a missing ZMQ event must fail quickly.
            poll = poller.poll

            def timed():
                events = poll(3000)
                self.assertTrue(events)
                return events

            poller.poll = timed
            for i in range(3):
                with ctx.socket(zmq.ROUTER) as router:
                    router.linger = 0
                    router.bind(address)
                    if not i:
                        dealer.connect(address)
                        dealer.send(b"real ready")
                    else:
                        self.assertEqual(reconnect.poll(), [])
                    self.assertEqual(reconnect.poll(), [])
                    self.assertTrue(router.poll(3000))
                    self.assertEqual(router.recv_multipart(), [b"rank", b"real ready"])
                    self.assertFalse(router.poll(10))
                    router.send_multipart([b"rank", b"work"])
                    self.assertEqual(reconnect.poll(), [(dealer, zmq.POLLIN)])
                    self.assertEqual(dealer.recv(), b"work")
