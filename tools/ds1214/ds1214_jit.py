# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""SM120 EP16 kernels based on the FlashInfer nosync backend."""

from pathlib import Path

from flashinfer.jit import env as jit_env
from flashinfer.jit.core import gen_jit_spec, sm120a_nvcc_flags, write_if_different


def build(name):
    """EP16, NCCL GIN backend 3; distinct JIT keys for each layout."""
    from flashinfer.moe_ep.shims.sm120.cake_mxfp4.cake_jit import (
        GIN_BACKENDS,
        nccl_installation,
    )

    include, library = nccl_installation()
    is_session = name == "session"
    csrc = Path("/opt/ds1214") / ("target" if is_session else name)
    filename = (
        "megamoe_sm120_gin_session.cu" if is_session else "megamoe_sm120_mxfp4.cu"
    )
    flags = ["-std=c++17", "-DFLASHINFER_MEGAMOE_SM120_MAX_WORLD=32"]
    if not is_session:
        backend_flags = next(flags for t, flags in GIN_BACKENDS.values() if t == 3)
        flags.extend(
            [
                "-DFLASHINFER_MEGAMOE_SM120_GIN=1",
                "-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE",
                *backend_flags,
            ]
        )
    uri = "ds1214_1219_ep16_" + name + ("_r400" if name == "draft" else "")
    directory = jit_env.FLASHINFER_GEN_SRC_DIR / uri
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / filename
    write_if_different(source, (csrc / filename).read_text())
    return gen_jit_spec(
        uri,
        [source],
        extra_cuda_cflags=[*flags, *sm120a_nvcc_flags],
        extra_ldflags=[str(library), f"-Wl,-rpath,{library.parent}"],
        extra_include_paths=[csrc, include, jit_env.FLASHINFER_CSRC_DIR],
        **({} if is_session else {"use_fast_math": True}),
    )
