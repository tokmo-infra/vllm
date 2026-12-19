# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# DS1214 SM120: unchanged BF16 activations, E4M3 x 32x32 E8M0 scales.
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def apply(
    X,
    W,
    S,
    OUT,
    M,
    B: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    PACK: tl.constexpr,
):
    g = tl.program_id(1)
    n = tl.program_id(0) * B + tl.arange(0, B)
    m = tl.program_id(2) * N + tl.arange(0, N)
    acc = tl.full((N, B), 0.0, tl.float32)
    for i in range(4096 // K):
        k = i * K + tl.arange(0, K)
        x = tl.load(
            X + g * 4096 * M + m[:, None] * 4096 + k[None, :],
            mask=m[:, None] < M,
            other=0.0,
        )
        w = tl.load(W + g * 4194304 + n[:, None] * 4096 + k[None, :])
        if PACK:
            e = tl.load(
                S + g * 4096 + (n[:, None] // 32) * 128 + (k[None, :] // 32)
            ).to(tl.int32)
            scale = (e << 23).to(tl.float32, bitcast=True)
            w = (w.to(tl.float32) * scale).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        OUT + g * 1024 + m[:, None] * 8192 + n[None, :],
        acc.to(tl.bfloat16),
        mask=m[:, None] < M,
    )


@triton.jit
def _unpack_kernel(W, S, Y):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    e = tl.load(S + (i // 131072) * 128 + (i % 4096) // 32).to(tl.int32)
    tl.store(
        Y + i,
        (tl.load(W + i).to(tl.float32) * (e << 23).to(tl.float32, bitcast=True)).to(
            tl.bfloat16
        ),
    )


def unpack_weight(w, s):
    bf = torch.empty((8, 1024, 4096), device=w.device, dtype=torch.bfloat16)
    _unpack_kernel[(32768,)](w, s, bf)
    return bf


def project_packed(x, w, s, z):
    m = x.shape[0]
    if 0 < m <= 160 and x.transpose(0, 1).is_contiguous() and x.dtype == torch.bfloat16:
        b, k, n, warps = (
            (32, 256, 16, 4)
            if m <= 16
            else ((32, 128, 32, 2) if m <= 32 else (64, 128, 32, 4))
        )
        apply[(1024 // b, 8, (m + n - 1) // n)](
            x, w, s, z, m, b, k, n, True, num_warps=warps, num_stages=3
        )
    else:
        bf = unpack_weight(w, s)
        torch.bmm(x.transpose(0, 1), bf.transpose(1, 2), out=z.transpose(0, 1))
