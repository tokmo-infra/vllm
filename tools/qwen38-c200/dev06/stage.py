# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify frozen dev06 source bytes and optionally stage a minimal image context."""

import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def load_role_sources():
    files = {"decode": {}, "prefill": {}}
    with (HERE / "source-map.tsv").open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            module = row["module"]
            for role, side in (("decode", "d"), ("prefill", "p")):
                source = row[f"{side}_source"]
                if source == "-":
                    continue
                if module in files[role]:
                    raise ValueError(f"duplicate {role} destination: {module}")
                path = REPO / source
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if digest != row[f"{side}_sha256"]:
                    raise ValueError(f"{role} source SHA256 mismatch: {source}")
                compile(data, str(path), "exec")
                files[role][module] = (data, digest)
    return files


def stage(files, out):
    out.mkdir()  # Refuse an existing context, even if empty.
    (out / "Dockerfile").write_bytes((HERE / "Dockerfile").read_bytes())
    for role, entries in files.items():
        for module, (data, _) in entries.items():
            target = out / role / module
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (out / f"{role}.sha256").write_text(
            "".join(f"{digest}  {module}\n" for module, (_, digest) in entries.items()),
            encoding="ascii",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, metavar="NEW_CONTEXT")
    args = parser.parse_args()
    files = load_role_sources()
    for role, entries in files.items():
        print(f"{role}: verified and compiled {len(entries)} modules")
    if args.stage:
        stage(files, args.stage)


if __name__ == "__main__":
    main()
