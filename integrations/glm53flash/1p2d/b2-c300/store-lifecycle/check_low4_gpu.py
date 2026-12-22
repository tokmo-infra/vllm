# SPDX-License-Identifier: Apache-2.0
"""Isolated SM120 check: vLLM wrapper, matched alternating graph replays."""

from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm
from flashinfer import fp4_quantize
import torch, statistics as st

s = torch.cuda.Stream()
torch.cuda.set_stream(s)
torch.manual_seed(20261221)
scale = torch.tensor([256.0], device="cuda")
alpha = scale.pow(-2)


def quant(m, k):
    return fp4_quantize(torch.randn(m, k, dtype=torch.bfloat16, device="cuda"), scale)


@torch.inference_mode()
def run(m, n, k):
    x, sx = quant(m, k)
    w, sw = quant(n, k)

    def op(backend):
        return flashinfer_scaled_fp4_mm(
            x, w, sx, sw, alpha, torch.bfloat16, backend=backend
        )

    graphs = []
    outputs = []
    for key in ("cutlass", "b12x"):
        op(key)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(16):
                y = op(key)
        graphs.append(g)
        outputs.append(y)
    times = [[], []]
    for i in range(12):
        if i:
            a, b = quant(m, k)
            x.copy_(a)
            sx.copy_(b)
        for j in [0, 1] if i % 2 == 0 else [1, 0]:
            g = graphs[j]
            g.replay()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(8):
                g.replay()
            b.record()
            b.synchronize()
            times[j].append(a.elapsed_time(b) * 1000 / 128)
        assert torch.isfinite(outputs[0]).all() and torch.equal(
            outputs[0].view(torch.int16), outputs[1].view(torch.int16)
        ), (m, n, k, i)
    print(
        m,
        n,
        k,
        "12/12 bitwise equal, cutlass b12x us:",
        *[round(st.median(v), 3) for v in times],
        flush=True,
    )


for n, k in [(4096, 4096), (4096, 2048), (24576, 4096), (4096, 12288)]:
    for m in (6, 12, 18, 24, 48):
        run(m, n, k)
