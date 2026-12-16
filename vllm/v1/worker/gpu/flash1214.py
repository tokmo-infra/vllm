# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""First-token guard for the Flash 1214 V2 decode worker only."""

from copy import copy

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
