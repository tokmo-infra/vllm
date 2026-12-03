#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regenerate the baseline diff, run static checks, and seal file checksums."""

import difflib
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    patch = []
    for old_name, new_name in [
        ("topology.json", "topology.json"),
        ("launch-templates.json", "launch-templates.json"),
        ("prefill-92.sh", "prefill-92.sh"),
        ("decode-93.sh", "decode-93.sh"),
        ("router-pd.sh", "router.sh"),
        ("mooncake-master-92.sh", "mooncake-master-92.sh"),
    ]:
        old = ROOT / "reference/production" / (old_name + ".txt")
        new = ROOT / new_name
        patch.extend(
            difflib.unified_diff(
                old.read_text().splitlines(True),
                new.read_text().splitlines(True),
                fromfile="production/" + old_name,
                tofile="experiment/" + new_name,
            )
        )
    for name in [
        "dynamo.env",
        "etcd.sh",
        "engine-entrypoint.sh",
        "engine-runtime-env.sh",
        "dynamo-entrypoint.sh",
        "sidecar-prefill-92.sh",
        "sidecar-decode-93.sh",
    ]:
        patch.extend(
            difflib.unified_diff(
                [],
                (ROOT / name).read_text().splitlines(True),
                fromfile="/dev/null",
                tofile="experiment/" + name,
            )
        )
    (ROOT / "reference/production-to-experiment.patch").write_text("".join(patch))
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "ops/validate_static.py"), "--write-report"],
        check=True,
    )
    entries = []
    paths = set(ROOT.rglob("*"))
    for name in ("bin", "wheels"):
        paths.update((ROOT / name).rglob("*"))
    for path in sorted(paths):
        rel = path.relative_to(ROOT)
        if (
            not path.is_file()
            or path.name == "SHA256SUMS"
            or any(part in ("state", "result", "__pycache__") for part in rel.parts)
            or path.suffix == ".pyc"
        ):
            continue
        entries.append(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel.as_posix()}\n"
        )
    (ROOT / "SHA256SUMS").write_text("".join(entries))
    print(f"Sealed {len(entries)} package files; runtime state and results excluded.")


if __name__ == "__main__":
    main()
