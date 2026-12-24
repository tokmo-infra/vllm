# SPDX-License-Identifier: Apache-2.0
ROWS = (100, 104, 108, 112)
PROJECTIONS = ((4096, 4096), (4096, 2048), (4096, 12288), (24576, 4096))
SHAPES = tuple((m, n, k) for n, k in PROJECTIONS for m in ROWS)
ENV = "GLM_WIDE_B12_EXTRA"


def token(shape):
    return ":".join(map(str, shape))
