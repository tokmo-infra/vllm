# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 prefill scheduling with bounded long batches under contention."""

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
    """Bound aggregate long work, including across Mamba chunk boundaries."""

    def __init__(self, ceiling, large, chunk, *, xl=False):
        self.ceiling = ceiling
        self.large = large
        self.chunk = chunk
        self.used = [0, 0]
        self.xl = xl
        self.handoff = False

    def limit(self, r, cached, budget):
        if cached >= r.num_prompt_tokens:
            return budget
        if _unc(r, cached) <= 8192:
            return max(0, budget - self.large)
        return min(self.chunk, budget, max(0, self.ceiling - self.used[1]))

    def charge(self, r, cached, n):
        if cached >= r.num_prompt_tokens:
            return
        large = _unc(r, cached) > 8192
        self.used[large] += n
        if large:
            self.large = max(0, self.large - n)
        elif (
            self.xl
            and cached + n >= r.num_prompt_tokens
            and r.kv_transfer_params
            and r.kv_transfer_params.get("do_remote_decode")
        ):
            self.handoff = True


class Elastic(Scheduler):
    _published = _interval = 0.0
    _progress = _busy = _rate = 0.0
    _steps = _protected = _aged = 0
    _short_tokens = _large_tokens = _mixed = 0
    _max_mixed_large = _limited_large = _reduced_steps = 0
    _handoff_until = _handoff_steps = 0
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
        # Async scheduling can queue a full batch before the result that
        # triggers the P/D send. Keep the next two forwards small, then
        # ramp up for four steps. Never carry the guard across an idle P.
        if not self.running:
            self._handoff_until = 0
        remaining = self._handoff_until - self.current_step
        if (
            not isinstance(self.waiting, FCFSRequestQueue)
            or self.cache_aware_window
            or not cfg.enable_chunked_prefill
            or not cap
            or self.adaptive_long_prefill_threshold
            or (total := sum(self.get_request_counts())) < (1 if remaining > 0 else 2)
        ):
            return None

        if not hasattr(self, "_hints"):
            self._hints: WeakKeyDictionary[Request, tuple[int, int]] = (
                WeakKeyDictionary()
            )
        half = budget // 2
        short = large = 0
        running_large = []
        xl = unresolved = False
        for r in self.running:
            left = r.num_prompt_tokens - r.num_computed_tokens
            if left <= 0:
                continue
            unc = _unc(r, r.num_computed_tokens)
            if unc <= 8192:
                short += min(left, cap)
            else:
                large += min(left, cap)
                running_large.append(left)
                xl |= unc > 65536

        # A pending fetch already knows its external match. Protect it before
        # completion, otherwise async scheduling queues full forwards ahead of it.
        for r in chain(self.kv_holding_waiting, self.waiting, self.async_kv_waiting):
            if short >= half:
                break
            if len(self.running) >= self.max_num_active_reqs:
                break
            cached = r.num_computed_tokens
            if r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                if not cached and r.num_prompt_tokens > 8192:
                    # A small batch cannot exceed the long ceiling. Avoid a
                    # speculative GPU lookup just to estimate a sparse hit.
                    if (total - 1) * cap <= half:
                        if running_large:
                            unresolved = True
                        continue
                    stats = r.prefill_stats
                    if stats and stats.num_prompt_tokens and not r.num_preemptions:
                        cached = stats.num_cached_tokens
                    else:
                        hint = self._hints.get(r)
                        if hint is None or hint[0] != r.num_prompt_tokens:
                            cached = self.kv_cache_manager.get_num_cached_tokens(r)
                            self._hints[r] = (r.num_prompt_tokens, cached)
                        else:
                            cached = hint[1]
                        if (
                            self.connector is not None
                            and r.num_prompt_tokens - cached > 8192
                        ):
                            unresolved = True
            elif r.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                continue
            left = max(1, r.num_prompt_tokens - cached)
            if left <= 8192:
                short += min(left, cap)
            else:
                large += min(left, cap)
                xl |= left > 65536 and (bool(cached) or self.connector is None)

        if not large and short >= half:
            # Avoid probing the tail of a hot queue. A later long admission
            # still obeys the ceiling, but reserves nothing from runnable hits.
            return PrefillShare(half, 0, cap)
        guarding = remaining > 0 and xl and bool(running_large)
        if not large or not (short or (unresolved and running_large) or guarding):
            return None
        # Never lend the protected half to long work. For sparse arrivals
        # behind XL chunks, keep forwards small even across KV wait steps.
        block = (
            self.cache_config.block_size if self.need_mamba_block_aligned_split else 1
        )
        ceiling = half
        if xl and short < half:
            demand = max(budget // 8, short)
            if guarding and not short and not unresolved and remaining <= 4:
                demand = max(demand, budget // 4)
            ceiling = min(half, (demand + block - 1) // block * block)
        ceiling = max(block, ceiling)
        chunk = max(block, fit_chunk(running_large, ceiling, cap))
        if guarding:
            self._handoff_steps += 1
        return PrefillShare(ceiling, min(ceiling, large), chunk, xl=xl)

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
            max_mixed_large=self._max_mixed_large,
            limited_large=self._limited_large,
            reduced_steps=self._reduced_steps,
            handoff_steps=self._handoff_steps,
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
            if share.handoff:
                self._handoff_until = self.current_step + 6
            self._protected += 1
            self._limited_large += share.used[1]
            self._reduced_steps += share.ceiling < self.max_num_scheduled_tokens // 2
            if all(share.used):
                self._max_mixed_large = max(self._max_mixed_large, share.used[1])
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
