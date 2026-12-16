# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""First-token guard for the Flash 1017 V2 decode worker only."""

from copy import copy
from hashlib import blake2s
from pathlib import Path
from time import monotonic

from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logit_bias import MAX_NUM_STOP_TOKEN_IDS

ASSISTANT = 128804
OPEN = 128821
CLOSE = 128822


def for_sampler(prompt: list[int] | None, params: SamplingParams) -> SamplingParams:
    # Only the renderer's open thinking boundary is eligible. Disabled
    # requests end in </think>. Do not override constrained sampling or
    # extend the one-step mask to the caller's longer min_tokens interval.
    if (
        not prompt
        or len(prompt) < 2
        or prompt[-1] != OPEN
        or prompt[-2] != ASSISTANT
        or params.thinking_token_budget == 0
        or params.min_tokens > 1
        or params.allowed_token_ids
        or params.structured_outputs is not None
        or params.max_tokens == 0
    ):
        return params

    # This set is consumed only by the GPU's min-length logit mask.
    # Never add CLOSE to stop_token_ids or change scheduler-visible state.
    # Preserve a preexisting first-step mask, including the size limit.
    masked = params.all_stop_token_ids if params.min_tokens else set()
    if CLOSE in masked or len(masked) >= MAX_NUM_STOP_TOKEN_IDS:
        return params
    local = copy(params)
    local.min_tokens = 1
    local._all_stop_token_ids = masked | {CLOSE}
    return local


class Canary:
    """Select once on V2 request admission. Never touch the per-token hot path."""

    def __init__(self, path: Path):
        self.path = path
        self.refresh_at = self.report_at = 0.0
        self.bps = self.seen = self.treated = 0

    def rate(self) -> int:
        try:
            with self.path.open("rb") as f:
                value = f.read(8)
                if len(value) >= 8:
                    return 0
        except OSError:
            return 0
        value = value.strip()
        if value.isdigit() and 1 <= len(value) <= 5 and int(value) <= 10000:
            return int(value)
        return 0

    def report(self):
        print(
            f"FLASH1017_GUARD bps={self.bps} admitted={self.seen} "
            f"masked={self.treated}",
            flush=True,
        )
        self.seen = self.treated = 0

    def __call__(
        self, req_id: str, prompt: list[int] | None, params: SamplingParams
    ) -> SamplingParams:
        now = monotonic()
        if now >= self.refresh_at:
            rate = self.rate()
            if self.seen and (self.bps != rate or now >= self.report_at):
                self.report()
            if self.bps != rate or now >= self.report_at:
                self.report_at = now + 30
            self.bps = rate
            self.refresh_at = now + 1
        self.seen += 1
        if not self.bps or not req_id:
            return params
        # NewRequestData.req_id is shared across the ranks of an engine.
        digest = blake2s(req_id.encode(), digest_size=8, person=b"ds411017").digest()
        if int.from_bytes(digest, "big") % 10000 >= self.bps:
            return params
        result = for_sampler(prompt, params)
        if result is not params:
            self.treated += 1
        return result


canary = Canary(Path("/opt/flash1017-rollout/bps"))
