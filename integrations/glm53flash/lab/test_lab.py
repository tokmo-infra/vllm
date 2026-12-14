# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import fcntl
import hashlib
import json
import os
import socket
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from glm_lab.cache import cache_id
from glm_lab.control import Endpoint, active, receive, send, transact
from glm_lab.metrics import attribute, parse
from glm_lab.policy import PolicyLoader
from glm_lab.screen import compare, consume, prompt, shortlist, summarize, validate


class Evidence(unittest.TestCase):
    def test_cache_partition(self):
        args = ["sha256:" + "a" * 64, "p", ["sm120"], ["main", "draft"], "compile-A"]
        key = cache_id(*args)
        for idx, value in enumerate(
            ["sha256:" + "b" * 64, "d", ["sm100"], ["other"], "compile-B"]
        ):
            other = args.copy()
            other[idx] = value
            self.assertNotEqual(key, cache_id(*other))
        with self.assertRaises(ValueError):
            cache_id("latest", *args[1:])

    def test_reconcile_hybrid_pd_last_token_per_rank(self):
        labels = 'engine="0",model_name="glm-5.3-flash"'
        lines = [
            f'vllm:prompt_tokens_by_source_total{{{labels},source="{k}"}} {n}'
            for k, n in (
                ("local_compute", 19),
                ("local_cache_hit", 80),
                ("external_kv_transfer", 0),
            )
        ]
        for k, v in (("sum", 100), ("count", 1)):
            lines.append(f"vllm:request_prompt_tokens_{k}{{{labels}}} {v}")
        after = parse(lines, 1)
        before = {"0": dict.fromkeys(after["0"], 0)}
        wave = {"rows": [dict(prompt=100, cached=80)], "seconds": 2}
        self.assertTrue(attribute(before, after, wave)["aligned"])
        after["0"]["local_compute"] += 1
        self.assertFalse(attribute(before, after, wave)["aligned"])
        with self.assertRaises(ValueError):
            attribute(after, before, wave)
        for invalid in [
            lines + lines,
            lines[:-1],
            [lines[0].split(" ")[0] + " nan", *lines[1:]],
        ]:
            with self.assertRaises(ValueError):
                parse(invalid, 1)

    def test_drift_veto(self):
        arms = [
            dict(policy="baseline"),
            dict(policy="fixed:256", comparison=dict(decision="REVERSE_CHECK")),
        ]
        self.assertEqual(shortlist(arms)["candidates"], ["fixed:256"])
        arms.append(
            dict(policy="baseline", comparison=dict(decision="STOP", p50=-6, seconds=0))
        )
        self.assertEqual(shortlist(arms)["status"], "BASELINE_DRIFT")
        arms[1]["p_metrics"] = {"aligned": False}
        self.assertEqual(shortlist(arms)["status"], "COUNTER_MISMATCH")
        for arm, local in zip(arms, [75, 50, 75]):
            arm["p_metrics"] = dict(
                aligned=True,
                totals=dict(local_cache_hit=local, external_kv_transfer=100 - local),
            )
        self.assertEqual(shortlist(arms)["status"], "CACHE_SOURCE_DRIFT")


class Replica(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir="/tmp")
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.nodes = []
        cls.endpoints = []
        for rank in range(4):
            node = SimpleNamespace(
                scheduler_config=SimpleNamespace(
                    long_prefill_token_threshold=512,
                    long_prefill_token_threshold_adaptive=True,
                ),
                max_num_scheduled_tokens=1536,
                busy=False,
                _plan_fcfs_prefill=lambda *args: "stock",
            )
            cls.nodes.append(node)
            cls.endpoints.append(
                Endpoint(
                    cls.root, rank, 4, PolicyLoader(node), lambda n=node: not n.busy
                )
            )

    def setUp(self):
        self.change("baseline")

    def change(self, policy=None):
        return transact(self.root, 4, policy)["ranks"]

    def test_switch_then_rollback_keeps_rank_identity(self):
        before = self.change()
        self.change("fixed:256")
        for n in self.nodes:
            self.assertFalse(n.adaptive_long_prefill_threshold)
            self.assertEqual(n.scheduler_config.long_prefill_token_threshold, 256)
        self.change("adaptive:512")
        for n in self.nodes:
            self.assertTrue(n.adaptive_long_prefill_threshold)
            self.assertIsNone(n._plan_fcfs_prefill(1, 1, 0, 1))
        self.change("baseline")
        self.change("rollback")
        self.assertEqual([r["policy"] for r in self.change()], ["adaptive:512"] * 4)
        self.assertEqual(
            [r["instance"] for r in before], [r["instance"] for r in self.change()]
        )

    def test_one_busy_rank_aborts_all_and_server_survives_closed_peers(self):
        before = self.change()
        for i in range(4):
            self.nodes[i].busy = True
            try:
                with self.assertRaisesRegex(ValueError, "busy"):
                    self.change("fixed:512")
            finally:
                self.nodes[i].busy = False
            self.assertEqual(before, self.change())
            self.assertTrue(all(n._plan_fcfs_prefill() == "stock" for n in self.nodes))
        self.change("adaptive:256")

    def test_invalid_policy_and_wrong_rank_count_do_not_commit(self):
        before = self.change()
        for invalid in ["fixed:1537", "adaptive:0", "../unsafe:512", "backfill:012"]:
            with self.assertRaises(ValueError):
                self.change(invalid)
        with self.assertRaises(ValueError):
            transact(self.root, 3, "fixed:512")
        self.assertEqual(self.change(), before)

    def test_coordinator_disconnect_before_rename_preserves_old_policy(self):
        old = self.change()
        epoch = "a" * 32
        pending = self.root / epoch
        pending.write_text(
            json.dumps(dict(epoch=epoch, policy="fixed:256", previous="baseline"))
        )
        with socket.socket(socket.AF_UNIX) as s:
            s.connect(str(self.root / "rank-0.sock"))
            with s.makefile("rwb") as stream:
                send(stream, {"epoch": epoch})
                self.assertEqual(receive(stream)["prepared"], epoch)
        self.assertEqual(self.change(), old)
        self.assertFalse(pending.exists())

    def test_exclusive_screen_rejects_manual_switch(self):
        with (self.root / "screen.lock").open("a") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.change("fixed:512")
            self.assertEqual(active(self.root)["policy"], "baseline")

    def test_install_new_planner_then_reject_changed_bytes(self):
        src = b"def plan(self, t, i, d, f): return min(t, i-d, f)\n"
        digest = hashlib.sha256(src).hexdigest()
        file = self.root / (digest + ".py")
        with patch.dict(os.environ, GLM_LAB_PLANNERS=str(self.root)):
            file.write_bytes(src)
            self.change(digest + ":512")
            for n in self.nodes:
                self.assertEqual(n._plan_fcfs_prefill(800, 400, 5, 512), 395)
            file.write_bytes(b"raise AssertionError")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self.change(digest + ":512")
            self.change("rollback")
            self.assertTrue(all(n._plan_fcfs_prefill() == "stock" for n in self.nodes))


class Wave(unittest.TestCase):
    def events(self, content="OK", reason="stop"):
        return [
            b'data: {"choices":[{"delta":{"reasoning":"x"}}]}',
            b"data: "
            + json.dumps(
                dict(
                    choices=[dict(delta=dict(content=content), finish_reason=reason)],
                    usage=dict(
                        prompt_tokens=33792,
                        completion_tokens=32,
                        prompt_tokens_details=dict(cached_tokens=32768),
                    ),
                )
            ).encode(),
            b"data: [DONE]",
        ]

    def test_stream_terminal_and_visible_answer(self):
        result = consume(self.events(), time.monotonic())
        self.assertLessEqual(result["ttft"], result["visible"])
        for events in [
            self.events()[:-1],
            self.events("bad"),
            self.events("", "length"),
            [b'data: {"error":true}'],
        ]:
            with self.assertRaises(ValueError):
                consume(events, time.monotonic())
        self.assertIsNone(
            consume(self.events("", "length"), time.monotonic(), 32)["visible"]
        )
        with self.assertRaises(ValueError):
            consume(self.events("", "length"), time.monotonic(), 33)

    def test_short_suffix_does_not_reuse_previous_arm(self):
        first, second = [json.loads(prompt(0, 8192, 1024, "same", 64, x)) for x in "AB"]
        self.assertEqual(first["messages"][:-1], second["messages"][:-1])
        self.assertNotEqual(
            first["messages"][-1]["content"][0], second["messages"][-1]["content"][0]
        )

    def test_cache_and_coverage(self):
        hot = [dict(slot=0, miss=1055, cached=32768)]
        prime = [dict(slot=0, cached=0, prompt=32799)]
        validate(prime, hot, [[32768, 1024]])
        for bad in [
            [],
            [dict(hot[0], cached=0)],
            [dict(hot[0], miss=5)],
            [dict(hot[0], error="timeout")],
        ]:
            with self.assertRaises(ValueError):
                validate(prime, bad, [[32768, 1024]])

    def test_no_win_on_tail_or_output_drift(self):
        def arm(latency, output=32, cached=32768):
            hot = dict(
                rows=[
                    dict(
                        slot=i,
                        prompt=33792,
                        cached=cached,
                        miss=33792 - cached,
                        output=output,
                        finish="stop",
                        ttft=t,
                        visible=t,
                    )
                    for i, t in enumerate(latency)
                ],
                seconds=max(latency) + 1,
            )
            return dict(hot=hot, summary=summarize(hot))

        a = arm([1, 1, 1])
        for b, decision in [
            (arm([0.5, 0.5, 1.2]), "STOP"),
            (arm([0.5] * 3, 22), "OUTPUT_DRIFT"),
            (arm([0.5] * 3, cached=32000), "UNMATCHED"),
            (arm([0.5] * 3), "REVERSE_CHECK"),
        ]:
            self.assertEqual(compare(a, b)["decision"], decision)
