# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One small correctness and coverage wave for a prepared FULL variant."""

import argparse
import json
import uuid
from pathlib import Path

from .restart import command
from .screen import validate, wave


def coverage(base, installed, after, restored):
    if not base:
        raise ValueError("empty rank group")
    identity = ("rank", "instance", "pid", "worker_pid")
    totals = {}
    for a, b, c, d in zip(base, installed, after, restored, strict=True):
        if any(a[k] != r[k] for k in identity for r in (b, c, d)):
            raise ValueError("rank identity changed")
        if (
            a["version"] != "baseline"
            or d["version"] != "baseline"
            or b["version"] == "baseline"
            or b["version"] != c["version"]
            or not b["captured"]
            or b["captured"] != c["captured"]
            or b["captured"].keys() != b["replays"].keys()
        ):
            raise ValueError("missing capture or graph version mismatch")
        for k, count in b["replays"].items():
            delta = c["replays"][k] - count
            if delta <= 0:
                raise ValueError(f"rank {a['rank']} bucket {k}: no replay")
            totals[k] = totals.get(k, 0) + delta
    return totals


def check(args, report):
    def step(key):
        data = command(args.root, dict(target="graph", key=key))
        report["commands"].append(data)
        return data["ranks"]

    salt = uuid.uuid4().hex
    plans = [(args.prefix, 1024)] * args.concurrency
    base = step("status")
    if any(r["version"] != "baseline" for r in base):
        raise RuntimeError("start with baseline")
    if any(r.get("cached", args.variant) != args.variant for r in base):
        raise RuntimeError("different cached graph; drop explicitly")
    report["cold"] = prime = wave(args, plans, salt, True, "A")
    if any(row.get("cached") != 0 for row in prime["rows"]):
        raise RuntimeError("bad answer or unexpected cold hit")
    installed = step(args.variant)
    try:
        report["hot"] = hot = wave(args, plans, salt, False, "A")
        after = step("status")
    finally:
        restored = step("baseline")
    validate(prime["rows"], hot["rows"], plans)
    report["replays"] = coverage(base, installed, after, restored)
    report["passed"] = True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--url", required=True, help="isolated lab chat completions URL")
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=1024)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("variant", help="SHA256:6,12 for K5")
    args = p.parse_args()
    if (
        not 1 <= args.concurrency <= 128
        or not 1024 <= args.prefix <= 200000
        or ":" not in args.variant
    ):
        p.error("invalid wave or variant")
    args.key = args.key_file.read_text().strip()
    args.output, args.timeout, args.fixed = 512, 120, False
    report = dict(passed=False, commands=[])
    with args.out.open("x") as f:
        try:
            check(args, report)
        finally:
            json.dump(report, f)
    print("GRAPH_OK", report["commands"][1]["elapsed_ms"], report["replays"])


if __name__ == "__main__":
    main()
