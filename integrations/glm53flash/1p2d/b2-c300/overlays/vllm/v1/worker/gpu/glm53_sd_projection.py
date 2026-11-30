# SPDX-License-Identifier: Apache-2.0
"""One TP1 BF16 q_b projection for small D verify graphs; no quantization."""

from vllm.triton_utils import tl, triton

K = 1536
N = 16384
ROWS = (4, 6, 8, 12)


@triton.jit
def glm53_tp1_bf16_qb_v1(X, W, Y, M: tl.constexpr):
    row = tl.arange(0, 16)
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    lane = tl.arange(0, 64)
    acc = tl.full((16, 32), 0, tl.float32)
    for k in range(24):
        kk = k * 64 + lane
        x = tl.load(X + row[:, None] * 1536 + kk[None, :], row[:, None] < M, 0)
        w = tl.load(W + col[None, :] * 1536 + kk[:, None])
        acc = tl.dot(x, w, acc)
    tl.store(
        Y + row[:, None] * 16384 + col[None, :], acc.to(tl.bfloat16), row[:, None] < M
    )


def project(x, weight):
    out = x.new_empty((x.shape[0], N))
    glm53_tp1_bf16_qb_v1[(N // 32,)](x, weight, out, x.shape[0], num_warps=4)
    return out
