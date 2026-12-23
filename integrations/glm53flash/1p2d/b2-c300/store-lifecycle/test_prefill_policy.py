# SPDX-License-Identifier: Apache-2.0
"""Offline behavioral checks against the released P overlay (no GPU imports)."""

import ast
import itertools
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as Obj

RequestStatus = Obj(WAITING=1, RUNNING=2, PREEMPTED=3, WAITING_FOR_REMOTE_KVS=4)
SchedulingPolicy = Obj(FCFS=1)
PauseState = Obj(UNPAUSED=1)
source = Path(__file__).parent / "p-overlays/vllm/v1/core/sched/scheduler.py"
tree = ast.parse(source.read_bytes())
methods = [
    f
    for f in ast.walk(tree)
    if isinstance(f, ast.FunctionDef)
    and f.name in ("_order_by_remaining_prefill", "_bulk_prefill_cap")
]
exec(compile(ast.Module(methods, []), str(source), "exec"))


class Queue(deque):
    pop_request = deque.popleft
    prepend_request = deque.appendleft

    def peek_request(self):
        return self[0]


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
    def test_refill_preserves_peers_and_bounds_pressure(self):
        s = scheduler(item(20000), item(20000))
        s.scheduler_config = Obj(long_prefill_token_threshold=512, max_num_batched_tokens=1536)
        s.running = []
        s.max_num_active_reqs = 24
        s.num_waiting_for_streaming_input = 0
        s._pause_state = PauseState.UNPAUSED
        s.adaptive_long_prefill_threshold = True
        self.assertEqual(_bulk_prefill_cap(s, 1536, None), 768)
        s.running.append(s.waiting.popleft())
        self.assertEqual(_bulk_prefill_cap(s, 1536, 0), 768)
        self.assertEqual(_bulk_prefill_cap(s, 768, None), 768)
        s.waiting[0] = item(256)
        self.assertEqual(_bulk_prefill_cap(s, 1536, 0), 1280)
        s.waiting.clear()
        self.assertEqual(_bulk_prefill_cap(s, 1280, 0), 1280)
        s.waiting.extend([item(20000), item(20000)])
        self.assertEqual(_bulk_prefill_cap(s, 1536, 0), 512)
        s.waiting.clear()
        s.async_kv_waiting.append(item(1000))
        self.assertEqual(_bulk_prefill_cap(s, 1536, 0), 512)
        s.async_kv_waiting.clear()
        s.waiting.extend(item(128) for _ in range(9))
        self.assertEqual(_bulk_prefill_cap(s, 1536, 0), 512)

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

if __name__ == "__main__":
    unittest.main()
