# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import AsyncMock, Mock, patch

from glm_lab.bank import Counted, GraphBank, choose
from glm_lab.graph_check import coverage
from glm_lab.live import Discarded, operate


class Desc(NamedTuple):
    num_tokens: int
    num_ubatches: int = 1
    num_active_loras: int = 0


def group(**kwargs):
    return [
        dict(rank=i, instance=str(i), pid=i + 10, worker_pid=i + 20, version="baseline")
        | kwargs
        for i in range(16)
    ]


class BankTests(unittest.TestCase):
    def test_bounds(self):
        ds = [Desc(6), Desc(12), Desc(18, 2), Desc(24, 1, 1)]
        self.assertEqual(choose(ds, "k:6,12"), ("k", [Desc(12), Desc(6)]))
        for key in ("k:0", "k:-6", "k:6,6", "k:12,", "k:18", "k:24", "k:1", "k:", "k"):
            with self.assertRaises(ValueError, msg=key):
                choose(ds, key)
        with self.assertRaises(ValueError):
            choose(ds + [Desc(6, 2)], "k:6")

    def test_table(self):
        original = {Desc(6): Mock(), Desc(12): Mock()}
        m = SimpleNamespace(graphs=original)
        bank = GraphBank(SimpleNamespace(cudagraph_manager=m))
        g = Counted(Mock())
        bank._prepare = Mock(
            side_effect=[
                ("capture:key", (True,)),
                ("reset", None),
                ("cached", None),
                ("reset", None),
            ]
        )
        bank._capture = Mock(return_value=({Desc(6): g}, '{"6":42}', object()))
        bank.run("prepare", "k")
        with self.assertRaises(RuntimeError):
            bank.run("commit", "k")
        bank.run("capture", "k")
        self.assertIs(m.graphs, original)
        bank.run("commit", "k")
        self.assertIs(m.graphs[Desc(12)], original[Desc(12)])
        m.graphs[Desc(6)].replay()
        self.assertEqual(g.calls, 1)
        for k in ("baseline", "k"):
            bank.run("prepare", k)
            bank.run("commit", k)
            self.assertIs(m.graphs[Desc(6)], g if k == "k" else original[Desc(6)])
        bank._capture.assert_called_once()
        bank.run("prepare", "drop")
        torch = Mock()
        with patch.dict("sys.modules", torch=torch):
            bank.run("commit", "drop")
        torch.accelerator.synchronize.assert_called_once()
        self.assertIsNone(bank.saved)
        self.assertEqual(m.graphs, original)

    def test_coverage(self):
        base = group()
        b = group(version="k", captured={"6": 42}, replays={"6": 3})
        c = group(version="k", captured={"6": 42}, replays={"6": 5})
        self.assertEqual(coverage(base, b, c, base), {"6": 32})
        for bad in [c[:-1], c[:-1] + [b[-1]], c[:-1] + [dict(c[-1], worker_pid=88)]]:
            with self.assertRaises(ValueError):
                coverage(base, b, bad, base)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_reject_asymmetric_before_collective(self):
        pre = group(plan="capture:x")
        pre[-1]["plan"] = "cached"
        call = AsyncMock(side_effect=[group(), pre, group()])
        with self.assertRaisesRegex(Discarded, "different capture plans"):
            await operate(
                SimpleNamespace(call_utility_all_async=call), 16, "graph", "k"
            )
        self.assertEqual(
            [c.args[2] for c in call.call_args_list], ["status", "prepare", "discard"]
        )

    async def test_bad_evidence_blocks_commit(self):
        built = group(evidence="1")
        built[-1]["evidence"] = "0"
        call = AsyncMock(side_effect=[group(), group(plan="capture:x"), built])
        with self.assertRaisesRegex(RuntimeError, "coverage differs"):
            await operate(
                SimpleNamespace(call_utility_all_async=call), 16, "graph", "k"
            )
        self.assertEqual(call.call_args.args[2], "capture")

    async def test_cached_no_collective(self):
        for key in ("k", "drop"):
            rows = group(version="baseline" if key == "drop" else key)
            call = AsyncMock(
                side_effect=[
                    group(),
                    group(plan="reset" if key == "drop" else "cached"),
                    rows,
                ]
            )
            await operate(
                SimpleNamespace(call_utility_all_async=call), 16, "graph", key
            )
            self.assertEqual(
                [c.args[2] for c in call.call_args_list],
                ["status", "prepare", "commit"],
            )
