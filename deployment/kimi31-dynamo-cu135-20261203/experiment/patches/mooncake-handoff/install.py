#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Install the pinned Mooncake handoff file in this container's vLLM package."""

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def install(target, verify_only=False):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    payload = (ROOT / "mooncake_connector.py").read_bytes()
    expected = manifest["patched_sha256"]
    if hashlib.sha256(payload).hexdigest() != expected:
        raise RuntimeError("Mooncake handoff payload checksum mismatch")
    target = Path(target).resolve(strict=True)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual == expected:
        return {"status": "verified", "target": str(target), "sha256": expected}
    if verify_only or actual != manifest["base_sha256"]:
        raise RuntimeError(f"Unexpected Mooncake source at {target}: {actual}")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
        temporary = Path(staged.name)
        staged.write(payload)
    try:
        temporary.chmod(target.stat().st_mode & 0o777)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    # Avoid an old timestamp-based bytecode cache after replacing the source.
    for cached in (target.parent / "__pycache__").glob(f"{target.stem}.*.pyc"):
        cached.unlink()
    return {"status": "installed", "target": str(target), "sha256": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("Cannot locate the installed vLLM package")
    root = Path(next(iter(spec.submodule_search_locations)))
    target = (
        root / "distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py"
    )
    print(json.dumps(install(target, args.verify)))


if __name__ == "__main__":
    main()
