# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate off-path, then install the selected budget planner on an idle P."""

import copy
import hashlib
import inspect
import os
import types
from pathlib import Path


def no_grants(self, tokens, inputs, draft_slots, fair):
    return None


class PolicyLoader:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.original = scheduler.scheduler_config
        self.planner = scheduler._plan_fcfs_prefill

    def __call__(self, policy):
        s = self.scheduler
        cfg = self.original
        planner = self.planner
        if policy != "baseline":
            mode, _, threshold = policy.partition(":")
            if (
                not threshold.isascii()
                or not threshold.isdecimal()
                or threshold.startswith("0")
                or int(threshold) > s.max_num_scheduled_tokens
            ):
                raise ValueError("invalid policy or threshold above startup budget")
            cfg = copy.copy(cfg)
            cfg.long_prefill_token_threshold = int(threshold)
            cfg.long_prefill_token_threshold_adaptive = mode != "fixed"
            if mode in {"fixed", "adaptive"}:
                planner = types.MethodType(no_grants, s)
            elif mode != "backfill":
                if len(mode) != 64 or any(c not in "0123456789abcdef" for c in mode):
                    raise ValueError("expected a planner SHA256")
                # Only locally installed, trusted Python from the opt-in read-only
                # mount. Never accept code or file names from the socket.
                path = Path(os.environ["GLM_LAB_PLANNERS"]) / (mode + ".py")
                source = path.read_bytes()
                if path.is_symlink() or hashlib.sha256(source).hexdigest() != mode:
                    raise ValueError("planner hash mismatch")
                module = types.ModuleType("lab_" + mode)
                exec(compile(source, str(path), "exec"), module.__dict__)
                planner = types.MethodType(module.plan, s)
                inspect.signature(planner).bind(1, 1, 0, 1)

        def apply():
            s.scheduler_config = cfg
            s.adaptive_long_prefill_threshold = (
                cfg.long_prefill_token_threshold_adaptive
            )
            s._plan_fcfs_prefill = planner

        return apply
