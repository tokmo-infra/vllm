# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select a persistent compiler-cache namespace without trusting Docker tags."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def cache_id(image, role, gpu, configs, runtime):
    if (
        not image.startswith("sha256:")
        or len(image) != 71
        or any(c not in "0123456789abcdef" for c in image[7:])
    ):
        raise ValueError("pin an image ID, not a mutable tag")
    if role not in ("p", "d") or not gpu or not configs or not runtime:
        raise ValueError("incomplete cache identity")
    key = dict(image=image, role=role, gpu=gpu, configs=configs, runtime=runtime)
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--role", choices=["p", "d"], required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--draft", type=Path, required=True)
    ap.add_argument(
        "--runtime",
        type=Path,
        required=True,
        help="fixed startup/graph manifest; omit live policies",
    )
    args = ap.parse_args()
    gpu = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    configs = [
        hashlib.sha256((path / "config.json").read_bytes()).hexdigest()
        for path in (args.model, args.draft)
    ]
    key = cache_id(
        args.image_id,
        args.role,
        gpu,
        configs,
        hashlib.sha256(args.runtime.read_bytes()).hexdigest(),
    )
    root = args.root.resolve() / args.role / key
    for subdir in ("cache", "tilelang", "triton", "inductor"):
        (root / subdir).mkdir(mode=0o700, parents=True, exist_ok=True)
    print(root)


if __name__ == "__main__":
    main()
