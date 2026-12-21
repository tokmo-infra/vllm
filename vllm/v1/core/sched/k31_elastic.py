# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive, work-conserving K31 prefill scheduling."""

import json
import os
import time
from itertools import chain
from pathlib import Path
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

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


def _unc(r, cached):
    # Keep a chunked prompt in its original class through the last chunk.
    if r.status == RequestStatus.RUNNING and r.prefill_stats and not r.num_preemptions:
        return r.prefill_stats.num_computed_tokens
    return r.num_prompt_tokens - cached


class PrefillShare:
    """Reserve up to half a step per class. Charge only successful allocations."""

    def __init__(self, short, large, chunk):
        self.short = short
        self.large = large
        self.chunk = chunk
        self.used = [0, 0]

    def limit(self, r, cached, budget):
        if cached >= r.num_prompt_tokens:
            return budget
        if _unc(r, cached) <= 8192:
            return max(0, budget - self.large)
        return min(self.chunk, max(0, budget - self.short))

    def charge(self, r, cached, n):
        if cached >= r.num_prompt_tokens:
            return
        large = _unc(r, cached) > 8192
        self.used[large] += n
        if large:
            self.large = max(0, self.large - n)
        else:
            self.short = max(0, self.short - n)


class Elastic(Scheduler):
    _published = _interval = 0.0
    _progress = _busy = _rate = 0.0
    _steps = _protected = _aged = 0
    _short_tokens = _large_tokens = _mixed = 0
    _telemetry = False

    def _can_probe_waiting(self, started):
        # Four running chunks can exhaust the budget before an L2/L3 load
        # even starts. Reuse the loads-only path and stop at the first miss.
        if self.connector is None or not self.waiting or started >= 16:
            return False
        stats = self.waiting.peek_request().prefill_stats
        return stats is not None and not stats.num_prompt_tokens

    def _plan(self):
        cfg = self.scheduler_config
        cap = cfg.long_prefill_token_threshold
        budget = min(self.max_num_scheduled_tokens, cfg.max_num_batched_tokens)
        if (
            not isinstance(self.waiting, FCFSRequestQueue)
            or self.cache_aware_window
            or not cfg.enable_chunked_prefill
            or not cap
            or self.adaptive_long_prefill_threshold
            or sum(self.get_request_counts()) * cap <= budget
        ):
            return None

        if not hasattr(self, "_hints"):
            self._hints: WeakKeyDictionary[Request, tuple[int, int]] = (
                WeakKeyDictionary()
            )
        half = budget // 2
        short = large = 0
        running_large = []
        for r in self.running:
            left = r.num_prompt_tokens - r.num_computed_tokens
            if left <= 0:
                continue
            if _unc(r, r.num_computed_tokens) <= 8192:
                short += min(left, cap)
            else:
                large += min(left, cap)
                running_large.append(left)

        # A remote hit is usable only after the connector completes its load.
        # A fresh GPU-only estimate is a hint, never used to charge the batch.
        # Stop as soon as the protected half is covered, even on a hot-only queue.
        for r in chain(self.kv_holding_waiting, self.waiting, self.async_kv_waiting):
            if short >= half:
                break
            if len(self.running) >= self.max_num_active_reqs:
                break
            cached = r.num_computed_tokens
            if r.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                if r.request_id not in self.finished_recving_kv_req_ids:
                    continue
            elif r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                if not cached and r.num_prompt_tokens > 8192:
                    hint = self._hints.get(r)
                    if hint is None or hint[0] != r.num_prompt_tokens:
                        cached = self.kv_cache_manager.get_num_cached_tokens(r)
                        self._hints[r] = (r.num_prompt_tokens, cached)
                    else:
                        cached = hint[1]
            else:
                continue
            left = max(1, r.num_prompt_tokens - cached)
            if left <= 8192:
                short += min(left, cap)
            else:
                large += min(left, cap)
        if not short or not large:
            return None
        short = min(half, short)
        chunk = fit_chunk(running_large, budget - short, cap)
        return PrefillShare(short, min(half, large), chunk)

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
            mixed_steps=self._mixed,
            mixed_short_tokens=self._short_tokens,
            mixed_large_tokens=self._large_tokens,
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
        share = None if throttle_prefills else self._plan()
        self._prefill_share = share
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self._prefill_share = None
        if share is not None:
            self._protected += 1
            if all(share.used):
                self._mixed += 1
                self._short_tokens += share.used[0]
                self._large_tokens += share.used[1]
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
