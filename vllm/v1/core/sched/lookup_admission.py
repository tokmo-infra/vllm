# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional FCFS tie-breaking for expiring external prefix lookups."""

import itertools
import math
import time
from collections import Counter
from collections.abc import Callable

from vllm.logger import init_logger
from vllm.v1.core.sched.request_queue import RequestQueue
from vllm.v1.metrics.stats import KV_FETCH_COMPLETED_WAITING
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class LookupAdmission:
    def __init__(self, window: int, margin_s: float, stats_interval_s: float):
        if type(window) is not int or not 0 <= window <= 256:
            raise ValueError("lookup_ready_window must be an integer in [0, 256]")
        if not math.isfinite(margin_s) or margin_s < 0:
            raise ValueError("lookup_ready_margin_s must be finite and nonnegative")
        if not math.isfinite(stats_interval_s) or stats_interval_s < 0:
            raise ValueError("kv_ready_stats_interval_s must be finite and nonnegative")
        self.window = window
        self.margin_s = margin_s
        self.stats_interval_s = stats_interval_s
        self.next_report = time.monotonic() + stats_interval_s
        self.counters: Counter[str] = Counter()
        self.ready: dict[Request, float] = {}

    def promote(
        self,
        queue: RequestQueue,
        deadline: Callable[[Request, float], float | None],
        now: float,
    ) -> None:
        """Keep the oldest peer first, then prefer hits expiring in the margin."""
        if min(len(queue), self.window) < 2:
            return
        peers: list[Request] = []
        for req in itertools.islice(queue, self.window):
            if req.status != RequestStatus.WAITING or req.num_computed_tokens:
                break
            peers.append(req)
        if len(peers) < 2:
            return
        oldest = min(peers, key=lambda r: r.arrival_time)
        urgent: list[tuple[float, Request]] = []
        rest: list[Request] = []
        for req in peers:
            if req is oldest:
                continue
            expiry = deadline(req, now)
            if expiry is not None and now < expiry <= now + self.margin_s:
                urgent.append((expiry, req))
            else:
                rest.append(req)
        if not urgent and oldest is peers[0]:
            return
        urgent.sort(key=lambda pair: pair[0])
        order = [oldest, *(req for _, req in urgent), *rest]
        if order == peers:
            return
        if self.stats_interval_s:
            self.counters["reordered_steps"] += 1
        for _ in peers:
            queue.pop_request()
        for req in reversed(order):
            queue.prepend_request(req)

    def observe(self, request: Request, stage: str | None, now: float) -> None:
        """Measure scheduler-visible ready time. Do not count aborts as admissions."""
        if stage == KV_FETCH_COMPLETED_WAITING:
            self.ready.setdefault(request, now)
        else:
            start = self.ready.pop(request, None)
            if (
                start is not None
                and stage is None
                and request.status == RequestStatus.RUNNING
            ):
                self.counters["ready_scheduled"] += 1
                self.counters["ready_wait_us_sum"] += int((now - start) * 1e6)
                if now - start >= 1:
                    self.counters["ready_wait_ge_1s"] += 1
        if now >= self.next_report:
            self.next_report = now + self.stats_interval_s
            logger.info("KV admission counters %s", dict(self.counters))
