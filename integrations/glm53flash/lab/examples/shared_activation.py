# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split the existing fused shared-expert activation to test the fusion boundary."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


def alternative(x):
    gate, up = x.chunk(2, dim=-1)
    z = torch.cat((gate.clamp(max=10.0), up.clamp(-10.0, 10.0)), dim=-1)
    out = torch.empty_like(gate, memory_format=torch.contiguous_format)
    torch.ops._C.silu_and_mul(out, z)
    return out


class Plan:
    def __init__(self, model, sizes):
        self.ops = [
            m._layer.act_fn for m in model.modules() if isinstance(m, SharedExperts)
        ]
        if not self.ops or any(
            (fn.swiglu_limit, fn.alpha, fn.beta) != (10.0, 1.0, 0.0) for fn in self.ops
        ):
            raise ValueError("expected GLM shared expert clamp=10, alpha=1, beta=0")
        self.signature = ("clamp", len(self.ops), sizes)
        for n in sizes:
            x = torch.arange(n * 4096, device="cuda", dtype=torch.float32).reshape(
                n, -1
            )
            for v in (x.sin() * 16, x.cos()):
                sample = v.bfloat16()
                ref = self.ops[0](sample)
                if not torch.isfinite(ref).all().item() or not torch.equal(
                    ref, alternative(sample)
                ):
                    raise ValueError("shared activation mismatch")

    @contextmanager
    def install(self):
        counts = {}

        def forward(x):
            if torch.cuda.is_current_stream_capturing():
                counts[x.shape[0]] = counts.get(x.shape[0], 0) + 1
            return alternative(x)

        with ExitStack() as stack:
            for op in self.ops:
                stack.enter_context(patch.object(op, "forward", forward))
            yield counts


prepare = Plan
