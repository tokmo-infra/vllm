# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Example: suppress small speculative loans to a long queue head."""

from vllm.v1.core.sched.scheduler import Scheduler


def plan(self, tokens, inputs, draft_slots, fair):
    grants = Scheduler._plan_fcfs_prefill(self, tokens, inputs, draft_slots, fair)
    if grants is None:
        return None
    if not grants.head_short and fair - grants.tail_tokens < 256:
        return None
    return grants
