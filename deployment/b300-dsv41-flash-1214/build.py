# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Assemble a minimal offline Docker context from the pinned production tree."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

BASE = "1b7ddf0ef7cf16fe6fd4e6adc7c2a7f596518e84"
REV = "533127d0a5d39456a564904b51df3a365b8cab28"


def build(repo, target):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])

    target.mkdir()
    paths = git("diff", "--name-only", BASE, REV, "--", "vllm").decode().splitlines()
    if len(paths) != 8 or not all(name.endswith(".py") for name in paths):
        raise ValueError("Unexpected production source delta")
    hashes = {}
    for name in paths:
        data = git("show", f"{REV}:{name}")
        compile(data, name, "exec")
        hashes[name] = hashlib.sha256(data).hexdigest()
        dest = target / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(data)
    (target / "vllm/tokmo_github_runtime_manifest.json").write_text(
        json.dumps(hashes, sort_keys=True, indent=2) + "\n"
    )
    (target / "files.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in hashes.items())
    )
    (target / "Dockerfile").write_bytes(
        Path(__file__).with_name("Dockerfile").read_bytes()
    )


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]))
