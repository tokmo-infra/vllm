# SPDX-License-Identifier: Apache-2.0
"""Offline behavioral checks against the released P overlay (no GPU imports)."""

import ast
import itertools
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as Obj

RequestStatus = Obj(WAITING=1)
SchedulingPolicy = Obj(FCFS=1)
source = Path(__file__).parent / "p-overlays/vllm/v1/core/sched/scheduler.py"
tree = ast.parse(source.read_bytes())
methods = [
    f
    for f in ast.walk(tree)
    if isinstance(f, ast.FunctionDef)
    and f.name in ("_order_by_remaining_prefill", "_refresh_prefill_policy")
]
exec(compile(ast.Module(methods, []), str(source), "exec"))


class Queue(deque):
    pop_request = deque.popleft
    prepend_request = deque.appendleft


def item(n, cached=0):
    return Obj(
        num_prompt_tokens=n,
        cached=cached,
        num_computed_tokens=0,
        status=1,
        priority=0,
        resumable=False,
        num_preemptions=0,
        has_encoder_inputs=False,
        skip_reading_external_kv=False,
        lora_request=None,
    )


def scheduler(*requests):
    return Obj(
        waiting=Queue(requests),
        policy=1,
        cache_config=Obj(enable_prefix_caching=True),
        cache_aware_window=0,
        async_kv_waiting=[],
        kv_holding_waiting=[],
        kv_cache_manager=Obj(get_num_cached_tokens=lambda r: r.cached),
    )


class PolicyTest(unittest.TestCase):
    def test_short_remaining_and_stable_ties(self):
        cold, hot, small = item(16000), item(140128, 140000), item(64)
        s = scheduler(cold, hot, small)
        _order_by_remaining_prefill(s)
        self.assertEqual(list(s.waiting), [hot, small, cold])
        self.assertEqual(hot.num_computed_tokens, 0)

    def test_bypass_and_barriers(self):
        cold = item(4000)
        s = scheduler(cold, *[item(80) for _ in range(4)])
        _order_by_remaining_prefill(s)
        self.assertIs(s.waiting[-1], cold)
        s.waiting = Queue([cold, item(64)])
        _order_by_remaining_prefill(s)
        self.assertIs(s.waiting[0], cold)
        for field in (
            "priority",
            "resumable",
            "skip_reading_external_kv",
            "num_preemptions",
        ):
            head = item(16000)
            setattr(head, field, 1)
            s = scheduler(head, item(16))
            _order_by_remaining_prefill(s)
            self.assertIs(s.waiting[0], head)

    def test_reload_and_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cap"
            s = Obj(
                _prefill_policy_path=path,
                _prefill_refresh_at=0,
                scheduler_config=Obj(max_num_batched_tokens=1536),
            )
            path.write_text("1536 short")
            _refresh_prefill_policy(s, 1)
            self.assertTrue(s._prefer_short)
            path.write_text("512")
            _refresh_prefill_policy(s, 1.1)
            self.assertEqual(s._prefill_cap, 1536)
            _refresh_prefill_policy(s, 1.3)
            self.assertEqual(s._prefill_cap, 512)
            self.assertFalse(s._prefer_short)
            for now, val in enumerate(
                ("9999 short", "768 short garbage", "0", "word", "x" * 70, None), 2
            ):
                if val is None:
                    path.unlink()
                else:
                    path.write_text(val)
                _refresh_prefill_policy(s, now)
                self.assertEqual(s._prefill_cap, 0)
                self.assertFalse(s._prefer_short)


if __name__ == "__main__":
    unittest.main()
