# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage the SM120 fix from FlashInfer PR 9808 for the 0.7.6 directory layout.

Run this on an extracted checkout of flashinfer-ai/flashinfer at
3e6c0dd5c2de6e3af2e5712b65854e8d00ebdebf. Only six files need to be
present. Bind the six outputs read-only at the same relative paths under
site-packages. Do not mix NCCL libraries between torch and the Device API.
"""

import argparse
import hashlib
from pathlib import Path

ROOT = "flashinfer/moe_ep"
CAKE = f"{ROOT}/kernels/cake/mxfp4_megamoe_sm120"
BACKEND = f"{ROOT}/backends/mega/kernel/sm120"
FILES = {
    "flashinfer/jit/megamoe.py": (
        "4b56b139f4ec3ce27d1d099001f3b3b9879bfae0f38a2e7a1fdaae4444da4ce7"
    ),
    f"{BACKEND}/mxfp4_mxfp8_bf16_cake/cake_backend.py": (
        "53f2bd90d574036d199cf2099ecdc0aa75eafdd4e98d39c7296bfc11a5afe842"
    ),
    f"{CAKE}/cake_sm120_megamoe_binding.cu": (
        "b30ae1336a5779301553a0a0eef4ad099ba942412ca7cc2f9e6ce74c6860b622"
    ),
    f"{CAKE}/cake_sm120_megamoe_manifest.json": (
        "ac2eb3cebd602190381231aec9795830986e5e4f77c1f620cda6e85e9b1f09d5"
    ),
    f"{CAKE}/cake_sm120_megamoe_nccl_check.cuh": (
        "5b90b7fc89716670dec7f9b96efaf46d3df80b84ac14aace95c40d387c3087fa"
    ),
    f"{ROOT}/shims/sm120/cake_mxfp4/cake_jit.py": (
        "0f1a22b2b3b1de22623d384f7905ffd7ff0baff60916bcde7a2d354031922117"
    ),
}
OLD = "flashinfer/moe_ep/kernel_src/sm120/cake_mxfp4_megamoe"


def stage(source: Path, output: Path) -> None:
    pending = {}
    for relative, expected in FILES.items():
        data = (source / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected FlashInfer source: {relative}")
        target = relative.replace(
            "flashinfer/moe_ep/kernels/cake/mxfp4_megamoe_sm120", OLD + "/src"
        ).replace("flashinfer/moe_ep/shims/sm120/cake_mxfp4", OLD + "/shim")
        if target.endswith(".py"):
            text = (
                data.decode()
                .replace(
                    "from flashinfer.moe_ep.shims._sources import source_root\n", ""
                )
                .replace(
                    'source_root("cake", "mxfp4_megamoe_sm120")',
                    'Path(__file__).resolve().parents[1] / "src"',
                )
                .replace(
                    "flashinfer.moe_ep.shims.sm120.cake_mxfp4.cake_jit",
                    OLD.replace("/", ".") + ".shim.cake_jit",
                )
                .replace(
                    "flashinfer.moe_ep.shims.sm120.cake_mxfp4", OLD.replace("/", ".")
                )
            )
            compile(text, target, "exec")
            data = text.encode()
        pending[target] = data
    output.mkdir(exist_ok=False, parents=True)
    for name, data in sorted(pending.items()):
        path = output / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), name, sep="  ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)
