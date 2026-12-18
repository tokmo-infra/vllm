# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive, work-conserving K31 prefill scheduling."""

import json
import os
import time
from copy import copy
from itertools import islice
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

LIVE = Path("/dev/shm/k31-sched-1218-a")


def bucket(left):
    return 0 if left <= 2048 else 1 if left <= 8192 else 2 if left <= 65536 else 3


def cost(cached, left):
    return left * (1 + (cached + left / 2) / 131072)


def fit_chunk(remaining, budget, cap):
    if sum(min(x, cap) for x in remaining) <= budget:
        return cap
    lo, hi = 0, cap
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(x, mid) for x in remaining) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return max(1, lo)


class Elastic(Scheduler):
    # Read-only cache lookups are bounded. The window does not cap admission.
    lookahead = 64
    max_bypasses = 8
    _oldest = None
    _bypasses = 0
    _published = _interval = 0.0
    _progress = _busy = _rate = 0.0
    _steps = _protected = _aged = 0
    _telemetry = False

    def _plan(self):
        cfg = self.scheduler_config
        cap = cfg.long_prefill_token_threshold
        if (
            not isinstance(self.waiting, FCFSRequestQueue)
            or self.cache_aware_window
            or not cfg.enable_chunked_prefill
            or not cap
            or self.adaptive_long_prefill_threshold
            or len(self.running) >= self.max_num_active_reqs
        ):
            return cap
        # vLLM drains the block-holding queue first. A transfer is usable only
        # after the connector acknowledges it. Never preempt or free a block.
        q = self.kv_holding_waiting or self.waiting
        if not q:
            return cap
        ready = []
        for r in islice(q, self.lookahead):
            if r.mm_features or r.lora_request:
                break
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if r.request_id not in self.finished_recving_kv_req_ids:
                    continue
                cached = r.num_computed_tokens
            elif r.status == RequestStatus.WAITING:
                cached = (
                    r.num_computed_tokens
                    or self.kv_cache_manager.get_num_cached_tokens(r)
                )
            else:
                break
            left = max(1, r.num_prompt_tokens - cached)
            ready.append((bucket(left), left, r))
        if not ready:
            return cap
        head = ready[0][2]
        if head.request_id != self._oldest:
            self._oldest, self._bypasses = head.request_id, 0
        budget = min(self.max_num_scheduled_tokens, cfg.max_num_batched_tokens)
        share = min(cap, budget // 4)
        short = sorted(
            (k, i, left)
            for i, (k, left, _) in enumerate(ready)
            if k < 2 and left <= share
        )
        if not short:
            return cap
        remaining = [
            max(
                0,
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens,
            )
            for r in self.running
        ]
        free = budget - sum(min(cap, n) for n in remaining)
        aged = self._bypasses >= self.max_bypasses and short[0][1] != 0
        if aged and free > 0:
            self._aged += 1
            return cap
        if aged and ready[0][0] < 2:
            short.sort(key=lambda x: x[1])
        front = []
        demand = 0
        for _, i, left in short:
            front.append(ready[i][2])
            demand += left
            if demand >= share:
                break
        if front[0] is not head:
            self._bypasses += 1
        if any(r is not ready[i][2] for i, r in enumerate(front)):
            q.remove_requests(front)
            q.prepend_requests(reversed(front))
        return fit_chunk(remaining, budget - min(share, demand), cap)

    def _measure(self, out, now):
        self._steps += 1
        total = 0.0
        for rid, n in out.num_scheduled_tokens.items():
            r = self.requests.get(rid)
            if r is None:
                continue
            start = max(0, r.num_computed_tokens - n)
            total += cost(start, min(n, max(0, r.num_prompt_tokens - start)))
        if self._interval and now - self._interval < 4:
            self._busy += now - self._interval
            self._progress += total
        self._interval = now if total or self.running or self.waiting else 0
        if now - self._published < 0.1:
            return
        self._published = now
        if self._busy >= 2.0 and self._progress:
            sample = self._progress / self._busy
            alpha = 0.4 if sample < self._rate else 0.15
            self._rate = self._rate * (1 - alpha) + sample * alpha
            self._progress = self._busy = 0.0
        running = [0.0] * 4
        for r in self.running:
            left = max(0, r.num_prompt_tokens - r.num_computed_tokens)
            running[bucket(left)] += cost(r.num_computed_tokens, left)
        rec = dict(
            enabled=True,
            at=time.time(),
            rate=self._rate,
            running=running,
            active=len(self.running),
            steps=self._steps,
            protected=self._protected,
            aged=self._aged,
            waiting=sum(self.get_request_counts()[1:]),
            fetching=len(self.kv_holding_waiting),
        )
        tmp = LIVE / "state.tmp"
        with tmp.open("w") as stream:
            stream.write(json.dumps(rec))
        os.replace(tmp, LIVE / "state.json")

    def schedule(self, throttle_prefills=False):
        now = time.monotonic()
        cfg = self.scheduler_config
        cap = cfg.long_prefill_token_threshold
        target = self._plan() if not throttle_prefills else cap
        if target != cap:
            self._protected += 1
            step = copy(cfg)
            step.long_prefill_token_threshold = target
            self.scheduler_config = step
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self.scheduler_config = cfg
        if self._telemetry:
            try:
                self._measure(out, now)
            except OSError:
                self._telemetry = False
        return out


class ElasticScheduler(Elastic):
    pass


class ElasticAsyncScheduler(Elastic, AsyncScheduler):
    pass


class K31ElasticScheduler:
    def __new__(cls, *, vllm_config, **kwargs):
        impl = (
            ElasticAsyncScheduler
            if vllm_config.scheduler_config.async_scheduling
            else ElasticScheduler
        )
        scheduler = impl(vllm_config=vllm_config, **kwargs)
        LIVE.mkdir(mode=0o755, exist_ok=True)
        if LIVE.is_symlink() or LIVE.stat().st_uid != os.getuid():
            raise RuntimeError("Invalid scheduler telemetry directory")
        scheduler._telemetry = True
        scheduler._rate = 60000.0
        return scheduler


class SchedulerStats:
    path = LIVE / "state.json"

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("path") != "/internal/k31-scheduler"
            or scope.get("method") != "GET"
            or not scope.get("client")
            or scope["client"][0] != "11.5.0.92"
        ):
            return await self.app(scope, receive, send)
        try:
            body = self.path.read_bytes()
        except OSError:
            body = b"{}"
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
