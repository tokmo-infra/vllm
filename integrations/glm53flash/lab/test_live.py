# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from glm_lab.handoff import inspect_pair, select
from glm_lab.live import Discarded, Lookup, PlannerSlot, Slot, operate, validate
from glm_lab.resident import Supervisor


class Slots(unittest.TestCase):
    def test_lookup(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, GLM_LAB_PLANNERS=d),
        ):
            code = (
                Path(__file__)
                .with_name("examples")
                .joinpath("short_lookup.py")
                .read_bytes()
            )
            key = hashlib.sha256(code).hexdigest()
            path = Path(d) / (key + ".py")
            path.write_bytes(code)
            store = SimpleNamespace(
                load_specs={}, lookup=Mock(return_value=(128, True))
            )
            original = store.lookup
            slot = Slot(store, "lookup", lambda fn, k: Lookup(store, fn, k))
            slot.run("prepare", key)
            self.assertIs(store.lookup, original)
            slot.run("discard", key)
            with self.assertRaises(RuntimeError):
                slot.run("commit", key)
            slot.run("prepare", key)
            slot.run("commit", key)
            req = SimpleNamespace(request_id="r", num_tokens=512)
            self.assertEqual(store.lookup(req, 0), (0, False))
            self.assertEqual(store.lookup(req, 64), (128, True))
            store.load_specs["r"] = object()
            self.assertEqual(store.lookup(req, 0), (128, True))
            self.assertEqual(original.call_count, 2)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                slot.run("prepare", key)
            self.assertEqual(slot.active, key)
            slot.run("prepare", "baseline")
            slot.run("commit", "baseline")
            self.assertIs(store.lookup, original)

    def test_planner(self):
        app = Mock()
        s = PlannerSlot(lambda _: app)
        s.run("prepare", "fixed:512")
        s.run("discard", "fixed:512")
        with self.assertRaises(RuntimeError):
            s.run("commit", "fixed:512")
        s.run("prepare", "adaptive:512")
        app.assert_not_called()
        self.assertEqual(s.run("commit", "adaptive:512")["version"], "adaptive:512")
        app.assert_called_once_with()

    def test_pair(self):
        a = dict(prefill=["http://a@0", "http://a@1"], decode=["d"])
        b = dict(prefill=["http://b@0", "http://b@1"], decode=["d"])
        self.assertEqual(inspect_pair(a, b, 2), "http://b/metrics")
        for other in (a, dict(b, decode=["d2"]), dict(b, prefill=["b@0"] * 2)):
            with self.assertRaises(ValueError):
                inspect_pair(a, other, 2)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "router.port"
            select(path, 100)
            select(path, 101)
            self.assertEqual(path.read_text(), "101")

    def test_uncertain(self):
        s = Supervisor(None, 2, (), "")
        s.current = Mock()
        s.current.read.side_effect = [(True, 0), {"error": "partial commit"}]
        with self.assertRaisesRegex(RuntimeError, "partial"):
            s.live(dict(target="gpu", key="baseline"))
        with self.assertRaisesRegex(RuntimeError, "ambiguous"):
            s.replace()
        self.assertEqual(s.current.pipe.send.call_count, 2)

    def test_rejected_resumes(self):
        s = Supervisor(None, 2, (), "")
        s.current = Mock()
        s.current.read.side_effect = [
            (True, 0),
            {"discarded": "bad plugin"},
            (False, 0),
        ]
        with self.assertRaisesRegex(Discarded, "bad plugin"):
            s.live(dict(target="store", key="unknown"))
        s.current.pipe.send.assert_called_with("resume")


class Wide(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.group = [
            dict(instance=str(i), rank=i, version="baseline") for i in range(16)
        ]
        self.client = SimpleNamespace(call_utility_all_async=AsyncMock())

    async def test_after_stream(self):
        busy = [*self.group[:-1], dict(busy=True)]
        new = [dict(r, version="k") for r in self.group]
        self.client.call_utility_all_async.side_effect = [
            busy,
            self.group,
            self.group,
            new,
        ]
        self.assertEqual(await operate(self.client, 16, "gpu", "k"), new)
        self.assertEqual(
            [c.args[2] for c in self.client.call_utility_all_async.call_args_list],
            ["status", "status", "prepare", "commit"],
        )

    async def test_prepare_failure(self):
        bad = [*self.group[:-1], dict(self.group[-1], error="bad plugin")]
        self.client.call_utility_all_async.side_effect = [self.group, bad, self.group]
        with self.assertRaisesRegex(Discarded, "bad plugin"):
            await operate(self.client, 16, "gpu", "k")
        self.client.call_utility_all_async.assert_called_with(
            "lab_step", "gpu", "discard", "k"
        )

    async def test_identity(self):
        g = self.group
        for bad in (g[1:], g[:-1] + [g[0]], g[:-1] + [dict(g[-1], instance="0")]):
            with self.assertRaises(ValueError):
                validate(bad, 16)
        self.client.call_utility_all_async.side_effect = [
            g,
            g,
            g[:-1] + [dict(g[-1], instance="new")],
        ]
        with self.assertRaisesRegex(RuntimeError, "identity"):
            await operate(self.client, 16, "gpu", "baseline")

    async def test_partial(self):
        self.client.call_utility_all_async.side_effect = [
            self.group,
            self.group,
            self.group,
        ]
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            await operate(self.client, 16, "gpu", "k")
