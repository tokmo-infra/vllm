# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ablation: move shared experts to main stream, leave EP collectives intact."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts

SERIAL = True


class Plan:
    def __init__(self, model, sizes):
        self.layers = [m for m in model.modules() if isinstance(m, SharedExperts)]
        if not self.layers or any(
            layer._stream is None
            or layer.enable_dbo
            or layer._disable_shared_experts_overlap
            or layer._mk_can_overlap_shared_experts()
            for layer in self.layers
        ):
            raise ValueError(
                "requires MoE shared experts eligible for auxiliary streams"
            )
        self.signature = ("shared_path", SERIAL, len(self.layers), sizes)

    @contextmanager
    def install(self):
        counts = {}

        def observe(fn):
            def forward(x):
                async_path = fn(x)
                if torch.cuda.is_current_stream_capturing():
                    stats = counts.setdefault(x.shape[0], {"aux": 0, "main": 0})
                    stats["aux" if async_path else "main"] += 1
                return async_path

            return forward

        with ExitStack() as stack:
            for layer in self.layers:
                if SERIAL:
                    stack.enter_context(patch.object(layer, "_stream", None))
                stack.enter_context(
                    patch.object(
                        layer, "maybe_forward_async", observe(layer.maybe_forward_async)
                    )
                )
            yield counts


prepare = Plan
