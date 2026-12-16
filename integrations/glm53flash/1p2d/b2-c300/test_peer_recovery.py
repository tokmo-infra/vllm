# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the D overlay without loading CUDA, vLLM or a bootstrap service."""

import __future__

import ast
import asyncio
import contextlib
import itertools
import unittest
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from enum import IntEnum
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import zmq.asyncio

SOURCE = Path(__file__).parent / (
    "overlays/vllm/distributed/kv_transfer/kv_connector/v1/"
    "mooncake/mooncake_connector.py"
)
PEER = ("engine", 0, 0)
ADDR = "tcp://test:1"
KEY = (PEER, ADDR)


def fixture():
    # Isolate the real pool and receiver as in test_monitor.py.
    tree = ast.parse(SOURCE.read_bytes())
    names = {
        "_PullGeneration",
        "_PullLease",
        "_IdlePullSockets",
        "MooncakeXferResponseStatus",
        "MooncakeXferResponse",
        "MooncakeConnectorWorker",
    }
    methods = {
        "_pull_peer_address",
        "_refresh_pull_address",
        "_pull_socket",
        "receive_kv_from_single_worker",
        "_refresh_directory",
        "_handle_failed_recv",
        "_complete_pull_task",
        "process_pulling_result",
    }
    tree.body = [n for n in tree.body if getattr(n, "name", None) in names]
    for node in tree.body:
        if node.name == "MooncakeConnectorWorker":
            node.body = [m for m in node.body if getattr(m, "name", None) in methods]
        if node.name == "MooncakeXferResponse":
            node.bases, node.keywords = [], []
            node.decorator_list = [ast.Name(id="dataclass", ctx=ast.Load())]
    ns = dict(
        zmq=zmq,
        asyncio=asyncio,
        itertools=itertools,
        OrderedDict=OrderedDict,
        asynccontextmanager=asynccontextmanager,
        dataclass=dataclass,
        IntEnum=IntEnum,
        logger=Mock(),
        envs=NS(VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=30),
        msgspec=NS(structs=NS(replace=replace)),
        _PULL_HEARTBEAT_IVL_MS=2000,
        _PULL_HEARTBEAT_TIMEOUT_MS=10000,
        _lost_peer_monitor=lambda _: contextlib.nullcontext(),
        _recv_unless_lost=AsyncMock(),
        make_zmq_socket=Mock(),
    )
    exec(
        compile(
            ast.fix_missing_locations(tree),
            str(SOURCE),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        ns,
    )
    return NS(**ns)


def dealer(*polls, error=None):
    sock = Mock()
    sock.poll = AsyncMock(side_effect=polls or [zmq.POLLOUT])
    sock.send = AsyncMock(side_effect=error)
    return sock


class Recovery(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        api = self.api = fixture()
        w = self.w = api.MooncakeConnectorWorker()
        self.pool = w._idle_pull_sockets = api._IdlePullSockets()
        w._kv_layout_id = 9
        self.pool.generation(KEY).acked_layout_id = 9
        w._remote_agents = {"engine": {0: {0: ADDR}}}
        w._pending_bootstrap_queries = {}
        self.query = w._connect_to_prefiller_bootstrap = AsyncMock(
            return_value=w._remote_agents
        )
        self.open = api.make_zmq_socket
        self.recv = api._recv_unless_lost
        w.async_zmq_ctx = None
        w._build_pull_metadata = lambda metas, **kw: kw
        w._encode_xfer_metadata = lambda m: b"full" if m["include_layout"] else b"short"
        w._xfer_resp_decoder = NS(decode=lambda x: x)
        w._is_hma_required = True
        w.xfer_stats, w._failed_recv_reqs = Mock(), Mock()
        w.finished_recving_reqs = set()
        self.recv.return_value = self.finish()

    def finish(self, rid="r", exchange=1, layout=9):
        return self.api.MooncakeXferResponse(
            0, ok_reqs=[rid], layout_id=layout, exchange_id=exchange
        )

    async def pull(self, rid="r"):
        meta = NS(
            d_req_id=rid,
            failed=False,
            local_block_ids=[[1]],
            pull_tasks_count=1,
            remote_bootstrap_addr="bootstrap",
        )
        await self.w.receive_kv_from_single_worker(ADDR, {rid: meta}, PEER)
        self.assertIn(rid, self.w.finished_recving_reqs)

    async def test_healthy_reuse_and_original_handshake(self):
        self.pool.generation(KEY).acked_layout_id = 0
        sock = dealer(0, zmq.POLLOUT, zmq.POLLOUT)
        self.open.return_value = sock
        self.recv.side_effect = [self.finish(), self.finish(exchange=2)]
        await self.pull()
        self.assertEqual(
            [c.kwargs["timeout"] for c in sock.poll.await_args_list], [2000, 2000]
        )
        sock.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.query.assert_awaited_once()
        self.query.reset_mock()
        await self.pull()
        self.open.assert_called_once()
        self.query.assert_not_awaited()
        self.assertEqual(sock.send.await_count, 2)
        sock.send.assert_awaited_with(b"short", flags=zmq.DONTWAIT)
        self.w._failed_recv_reqs.put.assert_not_called()

    async def test_unwritable_then_fresh_same_address(self):
        old, spare, other, new = dealer(0), dealer(), dealer(), dealer()
        self.pool.put(KEY, spare)
        self.pool.put(KEY, old)
        self.pool.put((("other", 0, 0), ADDR), other)
        self.open.return_value = new
        await self.pull()
        old.send.assert_not_awaited()
        spare.close.assert_called_once_with(linger=0)
        other.close.assert_not_called()
        self.query.assert_awaited_once()
        self.open.assert_called_once()
        self.assertEqual(self.open.call_args.args[1], ADDR)
        new.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.assertEqual(self.pool.count, 2)
        self.w._failed_recv_reqs.put.assert_not_called()

    async def test_handshake_and_again_share_one_refresh_and_replacement(self):
        first = dealer(0, zmq.POLLOUT, error=zmq.Again())
        second = dealer(error=zmq.Again())
        self.open.side_effect = [first, second]
        await self.pull()
        self.assertEqual(self.open.call_count, 2)
        self.query.assert_awaited_once()
        second.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.recv.assert_not_awaited()
        self.w._failed_recv_reqs.put.assert_called_once_with("r")
        self.assertEqual(self.pool.count, 0)

    async def test_retired_while_writable_does_not_send_on_old_socket(self):
        old, new = dealer(), dealer()
        self.pool.put(KEY, old)
        self.open.return_value = new

        async def retired(**kwargs):
            self.pool.invalidate(KEY, self.pool.generation(KEY))
            return zmq.POLLOUT

        old.poll.side_effect = retired
        await self.pull()
        old.send.assert_not_awaited()
        self.open.assert_called_once()
        self.query.assert_awaited_once()
        new.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.w._failed_recv_reqs.put.assert_not_called()

    async def test_persistent_poll_miss_is_bounded(self):
        first, second = dealer(0, 0), dealer(0)
        self.open.side_effect = [first, second]
        await self.pull()
        self.query.assert_awaited_once()
        self.assertEqual(self.open.call_count, 2)
        self.assertEqual((first.poll.await_count, second.poll.await_count), (2, 1))
        for sock in (first, second):
            sock.send.assert_not_awaited()
            sock.close.assert_called_once_with(linger=0)
        self.w._failed_recv_reqs.put.assert_called_once_with("r")

    async def test_again_refreshes_exact_rank_after_move(self):
        new = self.open.return_value = dealer()
        self.pool.put(KEY, dealer(error=zmq.Again()))

        async def moved(_):
            self.w._remote_agents["engine"][0] = {0: "moved", 1: "other"}
            return self.w._remote_agents

        self.query.side_effect = moved
        await self.pull()
        self.query.assert_awaited_once()
        self.assertEqual(self.open.call_args.args[1], "moved")
        new.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.w._failed_recv_reqs.put.assert_not_called()

    async def test_unknown_send_and_receive_failures_never_replay(self):
        for send_error, reply in [
            (ConnectionError(), None),
            (None, None),
            (None, zmq.Again()),
        ]:
            with self.subTest(send_error=send_error, reply=reply):
                sock = dealer(error=send_error)
                self.pool.put(KEY, sock)
                self.recv.side_effect = [reply]
                await self.pull()
                self.query.assert_not_awaited()
                self.open.assert_not_called()
                sock.send.assert_awaited_once()
                self.w._failed_recv_reqs.put.assert_called_once_with("r")
                self.w._failed_recv_reqs.reset_mock()
                self.assertNotIn(KEY, self.pool.generations)

    async def test_late_ack_and_failure_cannot_touch_successor(self):
        started, resume = asyncio.Event(), asyncio.Event()
        old, slow, bad, new = dealer(), dealer(), dealer(error=zmq.Again()), dealer()
        for sock in (bad, slow, old):
            self.pool.put(KEY, sock)
        self.open.return_value = new

        async def reply(sock, _):
            if sock is new:
                return self.finish("new", 3, layout=0)
            if sock is slow:
                started.set()
            await resume.wait()
            return self.finish("old") if sock is old else None

        self.recv.side_effect = reply
        async with asyncio.timeout(3):
            a = asyncio.create_task(self.pull("old"))
            b = asyncio.create_task(self.pull("slow"))
            await started.wait()
            await self.pull("new")
            current = self.pool.generation(KEY)
            resume.set()
            await asyncio.gather(a, b)
        self.assertIs(self.pool.generation(KEY), current)
        self.assertEqual(current.acked_layout_id, 0)
        self.assertEqual(self.pool.idle[KEY], [new])
        self.assertEqual(self.pool.count, 1)
        self.w._failed_recv_reqs.put.assert_called_once_with("slow")
        self.query.assert_awaited_once()
        for sock in (old, slow, bad):
            sock.close.assert_called_once_with(linger=0)

    async def test_missing_exact_rank_stops_before_replacement(self):
        self.query.return_value = {"engine": {0: {1: "other"}}}
        self.pool.put(KEY, dealer(0))
        await self.pull()
        self.open.assert_not_called()
        self.w._failed_recv_reqs.put.assert_called_once_with("r")

    async def test_layout_miss_remains_explicit_one_time_negotiation(self):
        first, second = dealer(), dealer()
        self.open.side_effect = [first, second]
        self.recv.side_effect = [
            self.api.MooncakeXferResponse(3, exchange_id=1),
            self.finish(exchange=2),
        ]
        await self.pull()
        first.send.assert_awaited_once_with(b"short", flags=zmq.DONTWAIT)
        second.send.assert_awaited_once_with(b"full", flags=zmq.DONTWAIT)
        self.query.assert_not_awaited()
        self.w._failed_recv_reqs.put.assert_not_called()


if __name__ == "__main__":
    unittest.main()
