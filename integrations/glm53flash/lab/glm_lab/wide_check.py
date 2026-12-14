# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One isolated Wide EP correctness run. No benchmark or traffic management."""

import argparse
import hashlib
import json
import time
import uuid
from pathlib import Path

from .restart import command
from .screen import validate, wave


def check(args, report):
    def step(target, key="status"):
        result = command(args.root, dict(target=target, key=key))
        report["commands"].append(result)
        rows = result["ranks"]
        if len(rows) != args.ranks:
            raise RuntimeError("unexpected group size")
        return rows

    def ask(prefix, tag, prime):
        result = wave(args, [(prefix, 1024)] * args.ranks, tag, prime, "A")
        report["waves"].append(result)
        rows = result["rows"]
        if any("error" in row or (prime and row["cached"]) for row in rows):
            raise RuntimeError("incorrect answer or unexpected cache hit")
        return rows

    for target in ("planner", "gpu", "store"):
        if any(r["version"] != "baseline" for r in step(target)):
            raise RuntimeError("start from an idle baseline")

    def digest(name):
        path = Path(__file__).resolve().parent.parent / "examples" / name
        return hashlib.sha256(path.read_bytes()).hexdigest()

    salt = uuid.uuid4().hex
    try:
        step("store", digest("short_lookup.py"))
        step("gpu", digest("lm_head.py"))
        ask(512, uuid.uuid4().hex, True)
        if not all(row["bypassed"] for row in step("store")):
            raise RuntimeError("Store policy not exercised on all ranks")
        prime = ask(4096, salt, True)
        before = step("gpu")
        report["prepare"] = command(args.root, "prepare")
        start = time.monotonic()
        report["switch"] = sw = command(args.root, "switch")
        if sw["previous"] == sw["api"]:
            raise RuntimeError("API not replaced")
        hot = ask(4096, salt, False)
        report["switch_to_wave_ok_s"] = time.monotonic() - start
        validate(prime, hot, [(4096, 1024)] * args.ranks)
        after = step("gpu")
        for old, new in zip(before, after, strict=True):
            if (
                any(
                    old[k] != new[k]
                    for k in ("rank", "instance", "pid", "worker_pid", "version")
                )
                or not 0 < old["replays"] < new["replays"]
                or new["fallback"]
            ):
                raise RuntimeError("identity drift or incomplete GPU graph coverage")
        if not all(r["version"] == digest("short_lookup.py") for r in step("store")):
            raise RuntimeError("Store version drift")
    finally:
        try:
            step("gpu", "baseline")
        finally:
            step("store", "baseline")
    ask(1024, uuid.uuid4().hex, True)
    report["passed"] = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--url", required=True, help="lab P chat completions endpoint, no Router"
    )
    p.add_argument("--ranks", type=int, default=16)
    args = p.parse_args()
    args.concurrency = args.ranks
    args.key = args.key_file.read_text().strip()
    args.timeout, args.output, args.fixed = 75, 512, False
    report = dict(passed=False, commands=[], waves=[])
    with args.out.open("x") as file:
        try:
            check(args, report)
        finally:
            json.dump(report, file)
    print("WIDE_OK", report["switch"]["elapsed_ms"], report["switch_to_wave_ok_s"])


if __name__ == "__main__":
    main()
