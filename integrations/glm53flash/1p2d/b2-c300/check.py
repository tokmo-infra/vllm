# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the frozen files and print Docker's exact role-specific bind flags."""

import argparse
import hashlib
import json
import shlex
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
SITE = PurePosixPath("/usr/local/lib/python3.14/dist-packages")


def verify():
    lock = json.loads((ROOT / "runtime-lock.json").read_text())
    overlay = ROOT / "overlays"
    if overlay.is_symlink():
        raise ValueError("symlinked overlays directory")
    expected = {}
    for role, count in (("p", 9), ("d", 11)):
        files = lock["roles"][role]
        if len(files) != count:
            raise ValueError(f"wrong overlay count: {role}")
        for name, digest in files.items():
            if expected.setdefault(name, digest) != digest:
                raise ValueError(f"conflicting role overlay: {name}")
    actual = set()
    for path in overlay.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlinked overlay: {path}")
        if path.is_dir():
            continue
        name = path.relative_to(overlay).as_posix()
        if not path.is_file() or (
            hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(name)
        ):
            raise ValueError(f"unexpected or changed overlay: {name}")
        actual.add(name)
    if actual != expected.keys():
        raise ValueError(f"missing overlays: {sorted(expected.keys() - actual)}")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mounts", choices=("p", "d"))
    args = parser.parse_args()
    lock = verify()
    if not args.mounts:
        print(f"{lock['profile']}: P=9 D=11; 14 unique overlays verified")
        return
    args_out = []
    for name in lock["roles"][args.mounts]:
        source = ROOT / "overlays" / name
        if any(c in str(source) for c in ',"\r\n'):
            raise ValueError("Docker mount source path contains a delimiter")
        args_out.extend(["--mount", f"type=bind,src={source},dst={SITE/name},readonly"])
    print(shlex.join(args_out))


if __name__ == "__main__":
    main()
