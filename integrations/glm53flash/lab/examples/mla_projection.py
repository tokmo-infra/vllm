# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 TP1 MLA projection swap. No KV or sparse attention ABI changes."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from vllm.model_executor.layers.mla import MultiHeadLatentAttentionWrapper


def project(layer, x):
    return torch.mm(x, layer.weight.T), None


class Plan:
    def __init__(self, model, sizes):
        self.layers = [
            m.q_b_proj
            for m in model.modules()
            if isinstance(m, MultiHeadLatentAttentionWrapper)
        ]
        if not self.layers or any(
            layer is None
            or not layer.return_bias
            or layer.tp_size != 1
            or layer.bias is not None
            or layer.weight.dtype != torch.bfloat16
            or layer.weight.ndim != 2
            or not layer.weight.is_contiguous()
            or type(layer.quant_method).__name__ != "UnquantizedLinearMethod"
            for layer in self.layers
        ):
            raise ValueError("expected unquantized TP1 q_b_proj")
        self.signature = (
            "q_b_proj",
            sizes,
            [tuple(layer.weight.shape) for layer in self.layers],
        )
        for layer in self.layers:
            for n in sizes:
                x = torch.arange(
                    n * layer.weight.shape[1],
                    device=layer.weight.device,
                    dtype=torch.float32,
                ).reshape(n, -1)
                for a in (x.sin().bfloat16(), x.cos().bfloat16()):
                    ref, bias = layer(a)
                    if (
                        bias is not None
                        or not torch.isfinite(ref).all().item()
                        or not torch.equal(ref, project(layer, a)[0])
                    ):
                        raise ValueError("projection mismatch")

    @contextmanager
    def install(self):
        counts = {}

        def wrap(layer):
            def forward(input_):
                if torch.cuda.is_current_stream_capturing():
                    counts[input_.shape[0]] = counts.get(input_.shape[0], 0) + 1
                return project(layer, input_)

            return forward

        with ExitStack() as stack:
            for layer in self.layers:
                stack.enter_context(patch.object(layer, "forward", wrap(layer)))
            yield counts


prepare = Plan
