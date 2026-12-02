# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the ABI3 CAP48 P2P extension without requiring a GPU device."""

import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

GEOMETRY_ABI = 3
VARIANT = "sharedprecision-dep-v1-p2p"
PIN_FILES = {"so_sha256": "native.so", "wrapper_sha256": "sm120_fp4.py"}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify(output, source_pins=None):
    manifest = output / "artifact-pins.json"
    require(
        {path.name for path in output.iterdir()}
        == {manifest.name, *PIN_FILES.values()},
        "Expected only the three baked CAP48 artifacts",
    )
    pins = json.loads(manifest.read_bytes())
    require(
        set(pins) == {"variant", "geometry_abi", *PIN_FILES}
        and pins["variant"] == VARIANT
        and type(pins["geometry_abi"]) is int
        and pins["geometry_abi"] == GEOMETRY_ABI,
        "Incompatible baked CAP48 manifest",
    )
    for key, name in PIN_FILES.items():
        path = output / name
        require(
            isinstance(pins[key], str)
            and len(pins[key]) == 64
            and all(c in "0123456789abcdef" for c in pins[key])
            and path.is_file()
            and not path.is_symlink()
            and sha256(path) == pins[key],
            f"Baked CAP48 artifact pin mismatch: {name}",
        )
    if source_pins is not None:
        expected = [
            digest
            for line in source_pins.read_text().splitlines()
            for digest, _, name in [line.partition("  ")]
            if name == "kernel/sm120_fp4.py"
        ]
        require(
            expected == [pins["wrapper_sha256"]],
            "Built wrapper differs from source pin",
        )


def build(output):
    import torch

    require(
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 12)
        and torch.__version__ == "2.14.0+cu130"
        and not list(Path("/dev").glob("nvidia*"))
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not os.environ.get("DG_SM120_FP4_MEGA_MOE_SO_NVFP4"),
        "Expected isolated linux/amd64 CPython 3.12 + Torch 2.14.0+cu130 build",
    )
    source = Path(__file__).resolve().parent / "kernel"
    wrapper = source / "sm120_fp4.py"
    spec = importlib.util.spec_from_file_location("_cap48_build", wrapper)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    author._SRC = str(source / "sm120_fp4_mega_moe.cu")
    ext = author._ext("nvfp4")
    require(
        ext.nvfp4
        and ext.nvfp4_geometry_abi == GEOMETRY_ABI
        and ext.max_world == 16
        and ext.max_local_experts == 256
        and ext.nvfp4_weight_layout == "flashinfer-cutlass-stock-v1"
        and ext.nvfp4_precision == "stock-boundaries-v1-p2p"
        and ext.nvfp4_variant == VARIANT,
        "Compiled extension disagrees with the CAP48 ABI",
    )
    for world in (2, 4, 8, 16):
        geometry = (world, 512 // world, 48, 2560, 640, 10)
        require(ext.supports_stock_geometry(*geometry), f"Unsupported DEP{world}")
        workspace = ext.p2p_workspace_bytes(*geometry)
        require(workspace > 0, f"Invalid DEP{world} P2P workspace")
        print(f"DEP{world} CAP48 P2P workspace: {workspace} bytes/rank")
    require(
        not ext.supports_stock_geometry(8, 64, 24, 2560, 640, 10),
        "ABI3 accepted an unqualified CAP24 geometry",
    )
    binary = Path(ext.__file__)
    elf = subprocess.check_output(["cuobjdump", "--list-elf", binary], text=True)
    require("sm_120a" in elf, "Expected an SM120a cubin")
    resources = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", binary], text=True
    )
    require(resources.count("sm120_fp4_mega_moe_kernel") == 4, "Missing kernel tiles")
    print(elf, resources)
    shutil.copyfile(binary, output / "native.so")
    shutil.copyfile(wrapper, output / wrapper.name)
    pins = {
        "variant": VARIANT,
        "geometry_abi": GEOMETRY_ABI,
        **{key: sha256(output / name) for key, name in PIN_FILES.items()},
    }
    receipt = json.dumps(pins, indent=2) + "\n"
    (output / "artifact-pins.json").write_text(receipt, encoding="utf-8")
    print(receipt, end="")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) in (2, 3) and args[0] == "--verify":
        verify(*(Path(arg) for arg in args[1:]))
    elif len(args) == 1:
        build(Path(args[0]))
    else:
        raise SystemExit(
            "usage: build_native.py OUTPUT | --verify OUTPUT [SOURCE_PINS]"
        )
